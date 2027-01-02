//
// Written by Nick Gildea (2017)
// Public Domain
//

#include "fast_dc.h"

#include "ng_mesh_simplify.h"
#include "qef_simd.h"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <glm/glm.hpp>
#include <stdint.h>
#include <vector>
#include <xmmintrin.h>

#ifdef _MSC_VER
#include <intrin.h>
#define ALIGN16 __declspec(align(16))
#else
#define ALIGN16 __attribute__((aligned(16)))
#endif

// ----------------------------------------------------------------------------

using glm::ivec4;
using glm::vec4;
using glm::vec3;
using glm::vec2;

// ----------------------------------------------------------------------------

const int VOXEL_GRID_SIZE = 128;
const float VOXEL_GRID_OFFSET = (float)VOXEL_GRID_SIZE / 2.f;

// ----------------------------------------------------------------------------

static const vec4 AXIS_OFFSET[3] =
{
	vec4(1.f, 0.f, 0.f, 0.f),
	vec4(0.f, 1.f, 0.f, 0.f),
	vec4(0.f, 0.f, 1.f, 0.f)
};

// ----------------------------------------------------------------------------

static const ivec4 EDGE_NODE_OFFSETS[3][4] =
{
	{ ivec4(0), ivec4(0, 0, 1, 0), ivec4(0, 1, 0, 0), ivec4(0, 1, 1, 0) },
	{ ivec4(0), ivec4(1, 0, 0, 0), ivec4(0, 0, 1, 0), ivec4(1, 0, 1, 0) },
	{ ivec4(0), ivec4(0, 1, 0, 0), ivec4(1, 0, 0, 0), ivec4(1, 1, 0, 0) },
};

// ----------------------------------------------------------------------------

// The two lookup tables below were calculated by expanding the IDs into 3d coordinates
// performing the calcuations in 3d space and then converting back into the compact form
// and subtracting the base voxel ID. Use of this lookup table means those calculations
// can be avoided at run-time.

const uint32_t ENCODED_EDGE_NODE_OFFSETS[12] =
{
	0x00000000,
	0x00100000,
	0x00000400,
	0x00100400,
	0x00000000,
	0x00000001,
	0x00100000,
	0x00100001,
	0x00000000,
	0x00000400,
	0x00000001,
	0x00000401,
};

// Maps (axis, corner in 0..3) of EDGE_NODE_OFFSETS to the matching slot in the
// original 12-edge traversal order so GenerateVertexData feeds Hermite edges to
// QEF in the identical order.
static const int EDGE_LOCAL_SLOT[3][4] =
{
	{ 0, 1, 2, 3 },
	{ 4, 6, 5, 7 },
	{ 8, 9, 10, 11 },
};

// ----------------------------------------------------------------------------

namespace {

struct EdgeRecord
{
	vec4 pos;
	vec4 normal;
	int voxels[4];
	bool winding;
};

struct VoxelEdges
{
	int edgeIdx[12];
};

struct ColumnSignBits
{
	uint64_t lo;
	uint64_t hi;
	uint8_t bit128;
};

static inline uint32_t HashVoxelID(uint32_t key)
{
	key ^= key >> 16;
	key *= 0x7feb352du;
	key ^= key >> 15;
	key *= 0x846ca68bu;
	key ^= key >> 16;
	return key;
}

// Compact open-addressed table mapping any uint32_t voxel ID to a dense vertex
// index >= 0. Uses val == -1 as empty sentinel so every 32-bit key is valid.
class VoxelIndexTable
{
public:
	explicit VoxelIndexTable(uint32_t initCap = 4096)
	{
		uint32_t cap = 16;
		while (cap < initCap)
		{
			cap <<= 1;
		}
		slots_.assign(cap, Slot{ 0u, -1 });
		mask_ = cap - 1;
	}

	int getOrInsert(uint32_t key, bool& inserted)
	{
		if ((count_ + 1) * 10 >= (mask_ + 1) * 7)
		{
			grow();
		}
		uint32_t slot = HashVoxelID(key) & mask_;
		while (slots_[slot].val != -1)
		{
			if (slots_[slot].key == key)
			{
				inserted = false;
				return slots_[slot].val;
			}
			slot = (slot + 1) & mask_;
		}
		const int idx = (int)count_++;
		slots_[slot].key = key;
		slots_[slot].val = idx;
		inserted = true;
		return idx;
	}

private:
	struct Slot
	{
		uint32_t key;
		int val;
	};

	void grow()
	{
		const uint32_t newCap = (mask_ + 1) << 1;
		std::vector<Slot> next(newCap, Slot{ 0u, -1 });
		const uint32_t nextMask = newCap - 1;
		for (uint32_t i = 0; i <= mask_; ++i)
		{
			if (slots_[i].val != -1)
			{
				uint32_t slot = HashVoxelID(slots_[i].key) & nextMask;
				while (next[slot].val != -1)
				{
					slot = (slot + 1) & nextMask;
				}
				next[slot] = slots_[i];
			}
		}
		slots_.swap(next);
		mask_ = nextMask;
	}

	std::vector<Slot> slots_;
	uint32_t mask_ = 0;
	uint32_t count_ = 0;
};

static inline int CountTrailingZeros64(uint64_t mask)
{
#if defined(_MSC_VER) && defined(_M_X64)
	unsigned long idx = 0;
	_BitScanForward64(&idx, mask);
	return (int)idx;
#elif defined(_MSC_VER)
	unsigned long idx = 0;
	if ((uint32_t)mask != 0)
	{
		_BitScanForward(&idx, (uint32_t)mask);
		return (int)idx;
	}
	_BitScanForward(&idx, (uint32_t)(mask >> 32));
	return (int)idx + 32;
#else
	return __builtin_ctzll(mask);
#endif
}

static inline __m128 SseAbsPs(__m128 x)
{
	const __m128 signMask = _mm_set1_ps(-0.f);
	return _mm_andnot_ps(signMask, x);
}

static inline __m128 Density4(
	const SuperPrimitiveConfig& config,
	__m128 px,
	__m128 py,
	__m128 pz)
{
	const __m128 invScale = _mm_set1_ps(1.f / 32.f);
	const __m128 scale = _mm_set1_ps(32.f);
	const __m128 zero = _mm_setzero_ps();

	// Division by 32.f is an exact power-of-2 exponent shift, matching p / 32.f.
	const __m128 dx = _mm_sub_ps(SseAbsPs(_mm_mul_ps(px, invScale)), _mm_set1_ps(config.s.x));
	const __m128 dy = _mm_sub_ps(SseAbsPs(_mm_mul_ps(py, invScale)), _mm_set1_ps(config.s.y));
	const __m128 dz = _mm_sub_ps(SseAbsPs(_mm_mul_ps(pz, invScale)), _mm_set1_ps(config.s.z));

	const __m128 rx = _mm_set1_ps(config.r.x);
	const __m128 negRx = _mm_set1_ps(-config.r.x);
	const __m128 ax = _mm_max_ps(_mm_add_ps(dx, rx), zero);
	const __m128 ay = _mm_max_ps(_mm_add_ps(dy, rx), zero);
	__m128 q = _mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(ax, ax), _mm_mul_ps(ay, ay)));
	q = _mm_add_ps(q, _mm_min_ps(negRx, _mm_max_ps(dx, dy)));

	const __m128 sw = _mm_set1_ps(config.s.w);
	q = _mm_sub_ps(SseAbsPs(_mm_add_ps(q, sw)), sw);

	const __m128 ry = _mm_set1_ps(config.r.y);
	const __m128 negRy = _mm_set1_ps(-config.r.y);
	const __m128 bx = _mm_max_ps(_mm_add_ps(q, ry), zero);
	const __m128 bz = _mm_max_ps(_mm_add_ps(dz, ry), zero);
	const __m128 sd = _mm_add_ps(
		_mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(bx, bx), _mm_mul_ps(bz, bz))),
		_mm_min_ps(negRy, _mm_max_ps(q, dz)));
	return _mm_mul_ps(sd, scale);
}

static inline float EvalSuperprimQ2D(float dx, float dy, float rx, float sw)
{
	const float ax = (dx + rx > 0.f) ? (dx + rx) : 0.f;
	const float ay = (dy + rx > 0.f) ? (dy + rx) : 0.f;
	const float maxXY = (dx > dy) ? dx : dy;
	const float minTerm = (-rx < maxXY) ? -rx : maxXY;
	const float q = std::sqrt(ax * ax + ay * ay) + minTerm;
	return std::fabs(q + sw) - sw;
}

static void EvalColumnSignBits(
	float qVal,
	float ry,
	const float* dzArr,
	int zBlockStart,
	int zBlockEnd,
	bool checkBit128,
	ColumnSignBits& out)
{
	out.lo = 0;
	out.hi = 0;
	out.bit128 = 0;

	const __m128 vq = _mm_set1_ps(qVal);
	const __m128 vry = _mm_set1_ps(ry);
	const __m128 vnegRy = _mm_set1_ps(-ry);
	const __m128 vzero = _mm_setzero_ps();
	const __m128 vbx = _mm_max_ps(_mm_add_ps(vq, vry), vzero);
	const __m128 vbx2 = _mm_mul_ps(vbx, vbx);

	for (int z = zBlockStart; z < zBlockEnd; z += 4)
	{
		const __m128 vdz = _mm_load_ps(&dzArr[z]);
		const __m128 vbz = _mm_max_ps(_mm_add_ps(vdz, vry), vzero);
		const __m128 vlen = _mm_sqrt_ps(_mm_add_ps(vbx2, _mm_mul_ps(vbz, vbz)));
		const __m128 vmin = _mm_min_ps(vnegRy, _mm_max_ps(vq, vdz));
		const __m128 vsd = _mm_add_ps(vlen, vmin);
		const uint64_t mask4 = (uint64_t)(unsigned)_mm_movemask_ps(_mm_cmplt_ps(vsd, vzero));
		if (z < 64)
		{
			out.lo |= (mask4 << z);
		}
		else
		{
			out.hi |= (mask4 << (z - 64));
		}
	}

	if (checkBit128)
	{
		const float dz = dzArr[VOXEL_GRID_SIZE];
		const float bx = (qVal + ry > 0.f) ? (qVal + ry) : 0.f;
		const float bz = (dz + ry > 0.f) ? (dz + ry) : 0.f;
		const float maxQZ = (qVal > dz) ? qVal : dz;
		const float sd = std::sqrt(bx * bx + bz * bz) + ((-ry < maxQZ) ? -ry : maxQZ);
		out.bit128 = (sd < 0.f) ? 1 : 0;
	}
}

static inline vec4 ComputeEdgeNormal(const SuperPrimitiveConfig& config, const vec4& pos)
{
	const float H = 0.001f;
	const __m128 px0 = _mm_set_ps(pos.x, pos.x, pos.x - H, pos.x + H);
	const __m128 py0 = _mm_set_ps(pos.y - H, pos.y + H, pos.y, pos.y);
	const __m128 pz0 = _mm_set1_ps(pos.z);
	ALIGN16 float r0[4];
	_mm_store_ps(r0, Density4(config, px0, py0, pz0));

	const __m128 px1 = _mm_set1_ps(pos.x);
	const __m128 py1 = _mm_set1_ps(pos.y);
	const __m128 pz1 = _mm_set_ps(pos.z, pos.z, pos.z - H, pos.z + H);
	ALIGN16 float r1[4];
	_mm_store_ps(r1, Density4(config, px1, py1, pz1));

	return glm::normalize(vec4(r0[0] - r0[1], r0[2] - r0[3], r1[0] - r1[1], 0.f));
}

} // namespace

// ----------------------------------------------------------------------------

// The "super primitve" -- use the parameters to configure different shapes from a single function
// see https://www.shadertoy.com/view/MsVGWG

float sdSuperprim(vec3 p, vec4 s, vec2 r)
{
	const vec3 d = glm::abs(p) - vec3(s);

	float q = glm::length(vec2(glm::max(d.x + r.x, 0.f), glm::max(d.y + r.x, 0.f)));
	q += glm::min(-r.x, glm::max(d.x, d.y));
	q = (glm::abs((q + s.w)) - s.w);

	return glm::length(vec2(glm::max(q + r.y, 0.f),
		glm::max(d.z + r.y, 0.f))) + glm::min(-r.y, glm::max(q, d.z));
}

// ----------------------------------------------------------------------------

float Density(const SuperPrimitiveConfig& config, const vec4& p)
{
	const float scale = 32.f;
	return sdSuperprim(vec3(p) / scale, vec4(config.s), vec2(config.r)) * scale;
}

// ----------------------------------------------------------------------------

uint32_t EncodeVoxelUniqueID(const ivec4& idxPos)
{
	return idxPos.x | (idxPos.y << 10) | (idxPos.z << 20);
}

// ----------------------------------------------------------------------------

ivec4 DecodeVoxelUniqueID(const uint32_t id)
{
	return ivec4(
		id & 0x3ff,
		(id >> 10) & 0x3ff,
		(id >> 20) & 0x3ff,
		0);
}

// ----------------------------------------------------------------------------

uint32_t EncodeAxisUniqueID(const int axis, const int x, const int y, const int z)
{
	return (x << 0) | (y << 10) | (z << 20) | (axis << 30);
}

// ----------------------------------------------------------------------------

float FindIntersection(const SuperPrimitiveConfig& config, const vec4& p0, const vec4& p1)
{
	// 16 uniform steps t_i = i / 16 (exact powers of 2 in binary32), evaluated
	// 4 steps at a time in SSE2 while preserving strict '<' first-min tie-breaking.
	static const ALIGN16 float kSteps[16] =
	{
		 0.f / 16.f,  1.f / 16.f,  2.f / 16.f,  3.f / 16.f,
		 4.f / 16.f,  5.f / 16.f,  6.f / 16.f,  7.f / 16.f,
		 8.f / 16.f,  9.f / 16.f, 10.f / 16.f, 11.f / 16.f,
		12.f / 16.f, 13.f / 16.f, 14.f / 16.f, 15.f / 16.f,
	};

	const __m128 one = _mm_set1_ps(1.f);
	const __m128 p0x = _mm_set1_ps(p0.x);
	const __m128 p0y = _mm_set1_ps(p0.y);
	const __m128 p0z = _mm_set1_ps(p0.z);
	const __m128 p1x = _mm_set1_ps(p1.x);
	const __m128 p1y = _mm_set1_ps(p1.y);
	const __m128 p1z = _mm_set1_ps(p1.z);

	float minValue = FLT_MAX;
	float bestT = 0.f;
	for (int base = 0; base < 16; base += 4)
	{
		const __m128 tv = _mm_load_ps(&kSteps[base]);
		const __m128 omt = _mm_sub_ps(one, tv);
		const __m128 px = _mm_add_ps(_mm_mul_ps(p0x, omt), _mm_mul_ps(p1x, tv));
		const __m128 py = _mm_add_ps(_mm_mul_ps(p0y, omt), _mm_mul_ps(p1y, tv));
		const __m128 pz = _mm_add_ps(_mm_mul_ps(p0z, omt), _mm_mul_ps(p1z, tv));
		const __m128 absD = SseAbsPs(Density4(config, px, py, pz));

		ALIGN16 float dv[4];
		_mm_store_ps(dv, absD);
		for (int k = 0; k < 4; ++k)
		{
			if (dv[k] < minValue)
			{
				minValue = dv[k];
				bestT = kSteps[base + k];
			}
		}
	}

	return bestT;
}

// ----------------------------------------------------------------------------

static void RecordCrossingEdge(
	const SuperPrimitiveConfig& config,
	int axis,
	int x,
	int y,
	int z,
	bool pNonNeg,
	VoxelIndexTable& voxelTable,
	std::vector<VoxelEdges>& voxelEdges,
	std::vector<EdgeRecord>& activeEdges)
{
	const ivec4 idxPos(x, y, z, 0);
	const vec4 p = vec4(x - VOXEL_GRID_OFFSET, y - VOXEL_GRID_OFFSET, z - VOXEL_GRID_OFFSET, 1.f);
	const vec4 q = p + AXIS_OFFSET[axis];

	const float t = FindIntersection(config, p, q);
	const vec4 pos = vec4(glm::mix(glm::vec3(p), glm::vec3(q), t), 1.f);
	const vec4 normal = ComputeEdgeNormal(config, pos);

	const int edgeIdx = (int)activeEdges.size();
	EdgeRecord rec;
	rec.pos = pos;
	rec.normal = normal;
	rec.winding = pNonNeg;

	const uint32_t baseNodeID = EncodeVoxelUniqueID(idxPos);
	const auto edgeNodes = EDGE_NODE_OFFSETS[axis];
	for (int i = 0; i < 4; ++i)
	{
		const ivec4 nodeIdxPos = idxPos - edgeNodes[i];
		const uint32_t nodeID = EncodeVoxelUniqueID(nodeIdxPos);
		bool inserted = false;
		const int vIdx = voxelTable.getOrInsert(nodeID, inserted);
		if (inserted)
		{
			VoxelEdges ve;
			for (int k = 0; k < 12; ++k)
			{
				ve.edgeIdx[k] = -1;
			}
			voxelEdges.push_back(ve);
		}

		const uint32_t expectedNodeID = baseNodeID - ENCODED_EDGE_NODE_OFFSETS[axis * 4 + i];
		if (nodeID == expectedNodeID)
		{
			voxelEdges[vIdx].edgeIdx[EDGE_LOCAL_SLOT[axis][i]] = edgeIdx;
			rec.voxels[i] = vIdx;
		}
		else
		{
			rec.voxels[i] = -1;
		}
	}

	activeEdges.push_back(rec);
}

// ----------------------------------------------------------------------------

// Evaluates each grid point's sign bit at most once using rolling YZ sign-bit
// slabs, hoisting the (x, y)-invariant q term out of the Z sweep. When r.y >= 0,
// q > 0 implies q + r.y >= r.y >= 0, sqrt((q+r.y)^2 + max(dz+r.y, 0)^2) >= q+r.y
// >= r.y, and min(-r.y, max(q, dz)) = -r.y, so sdSuperprim >= 0 for every z
// (and symmetrically for dz > 0); those columns/slices cannot contain negative
// densities and are culled without evaluating Z.
static void FindActiveVoxels(
	const SuperPrimitiveConfig& config,
	VoxelIndexTable& voxelTable,
	std::vector<VoxelEdges>& voxelEdges,
	std::vector<EdgeRecord>& activeEdges)
{
	const int S = VOXEL_GRID_SIZE + 1;
	const float invScale = 1.f / 32.f;

	ALIGN16 float dxArr[132];
	ALIGN16 float dyArr[132];
	ALIGN16 float dzArr[132];

	for (int i = 0; i < S; ++i)
	{
		const float coord = std::fabs((i - VOXEL_GRID_OFFSET) * invScale);
		dxArr[i] = coord - config.s.x;
		dyArr[i] = coord - config.s.y;
		dzArr[i] = coord - config.s.z;
	}
	for (int i = S; i < 132; ++i)
	{
		dzArr[i] = dzArr[S - 1];
	}

	const float rx = config.r.x;
	const float ry = config.r.y;
	const float sw = config.s.w;
	const bool canCull = (ry >= 0.f);

	int zBlockStart = 0;
	int zBlockEnd = VOXEL_GRID_SIZE;
	bool checkBit128 = true;

	if (canCull)
	{
		int zMin = S;
		int zMax = -1;
		for (int z = 0; z < S; ++z)
		{
			if (dzArr[z] <= 0.f)
			{
				if (zMin == S)
				{
					zMin = z;
				}
				zMax = z;
			}
		}
		if (zMax < 0)
		{
			return;
		}
		zBlockStart = (zMin & ~3);
		const int zMaxClamped = (zMax < VOXEL_GRID_SIZE) ? zMax : (VOXEL_GRID_SIZE - 1);
		zBlockEnd = ((zMaxClamped + 4) & ~3);
		if (zBlockEnd > VOXEL_GRID_SIZE)
		{
			zBlockEnd = VOXEL_GRID_SIZE;
		}
		checkBit128 = (dzArr[VOXEL_GRID_SIZE] <= 0.f);
	}

	std::vector<ColumnSignBits> slabA(S);
	std::vector<ColumnSignBits> slabB(S);
	ColumnSignBits* curSlab = slabA.data();
	ColumnSignBits* nextSlab = slabB.data();

	auto fillSlab = [&](int xIdx, ColumnSignBits* slab)
	{
		const float dx = dxArr[xIdx];
		for (int yIdx = 0; yIdx < S; ++yIdx)
		{
			const float qVal = EvalSuperprimQ2D(dx, dyArr[yIdx], rx, sw);
			if (canCull && qVal > 0.f)
			{
				slab[yIdx].lo = 0;
				slab[yIdx].hi = 0;
				slab[yIdx].bit128 = 0;
			}
			else
			{
				EvalColumnSignBits(qVal, ry, dzArr, zBlockStart, zBlockEnd, checkBit128, slab[yIdx]);
			}
		}
	};

	auto emitMask = [&](int axis, int xIdx, int yIdx, uint64_t mask, uint64_t pInsideBits, int zBase)
	{
		while (mask)
		{
			const int bit = CountTrailingZeros64(mask);
			mask &= (mask - 1);
			const bool pNonNeg = ((pInsideBits >> bit) & 1ULL) == 0;
			RecordCrossingEdge(config, axis, xIdx, yIdx, zBase + bit, pNonNeg, voxelTable, voxelEdges, activeEdges);
		}
	};

	fillSlab(0, curSlab);
	for (int x = 0; x < VOXEL_GRID_SIZE; ++x)
	{
		fillSlab(x + 1, nextSlab);
		for (int y = 0; y < VOXEL_GRID_SIZE; ++y)
		{
			const ColumnSignBits& col = curSlab[y];
			const ColumnSignBits& colX = nextSlab[y];
			const ColumnSignBits& colY = curSlab[y + 1];

			const uint64_t crossXLo = col.lo ^ colX.lo;
			const uint64_t crossXHi = col.hi ^ colX.hi;
			if (crossXLo) emitMask(0, x, y, crossXLo, col.lo, 0);
			if (crossXHi) emitMask(0, x, y, crossXHi, col.hi, 64);

			const uint64_t crossYLo = col.lo ^ colY.lo;
			const uint64_t crossYHi = col.hi ^ colY.hi;
			if (crossYLo) emitMask(1, x, y, crossYLo, col.lo, 0);
			if (crossYHi) emitMask(1, x, y, crossYHi, col.hi, 64);

			const uint64_t colZLo = (col.lo >> 1) | (col.hi << 63);
			const uint64_t colZHi = (col.hi >> 1) | ((uint64_t)col.bit128 << 63);
			const uint64_t crossZLo = col.lo ^ colZLo;
			const uint64_t crossZHi = col.hi ^ colZHi;
			if (crossZLo) emitMask(2, x, y, crossZLo, col.lo, 0);
			if (crossZHi) emitMask(2, x, y, crossZHi, col.hi, 64);
		}

		ColumnSignBits* tmp = curSlab;
		curSlab = nextSlab;
		nextSlab = tmp;
	}
}

// ----------------------------------------------------------------------------

static void GenerateVertexData(
	const std::vector<VoxelEdges>& voxelEdges,
	const std::vector<EdgeRecord>& activeEdges,
	MeshBuffer* buffer)
{
	MeshVertex* vert = &buffer->vertices[0];
	const size_t numVoxels = voxelEdges.size();

	for (size_t v = 0; v < numVoxels; ++v)
	{
		ALIGN16 vec4 p[12];
		ALIGN16 vec4 n[12];

		int idx = 0;
		const int* edgeSlots = voxelEdges[v].edgeIdx;
		for (int i = 0; i < 12; ++i)
		{
			const int ei = edgeSlots[i];
			if (ei >= 0)
			{
				const EdgeRecord& info = activeEdges[ei];
				p[idx] = info.pos;
				n[idx] = info.normal;
				idx++;
			}
		}

		ALIGN16 vec4 nodePos;
		qef_solve_from_points_4d(&p[0].x, &n[0].x, idx, &nodePos.x);

		vec4 nodeNormal(0.f);
		for (int i = 0; i < idx; i++)
		{
			nodeNormal += n[i];
		}
		nodeNormal *= (1.f / (float)idx);

		buffer->numVertices++;
		vert->xyz = nodePos;
		vert->normal = nodeNormal;
		vert++;
	}
}

// ----------------------------------------------------------------------------

static void GenerateTriangles(
	const std::vector<EdgeRecord>& activeEdges,
	MeshBuffer* buffer)
{
	MeshTriangle* tri = &buffer->triangles[0];
	const size_t numEdges = activeEdges.size();

	for (size_t i = 0; i < numEdges; ++i)
	{
		const EdgeRecord& edge = activeEdges[i];
		if (edge.voxels[0] < 0 || edge.voxels[1] < 0 || edge.voxels[2] < 0 || edge.voxels[3] < 0)
		{
			continue;
		}

		if (edge.winding)
		{
			tri->indices_[0] = edge.voxels[0];
			tri->indices_[1] = edge.voxels[1];
			tri->indices_[2] = edge.voxels[3];
			tri++;

			tri->indices_[0] = edge.voxels[0];
			tri->indices_[1] = edge.voxels[3];
			tri->indices_[2] = edge.voxels[2];
			tri++;
		}
		else
		{
			tri->indices_[0] = edge.voxels[0];
			tri->indices_[1] = edge.voxels[3];
			tri->indices_[2] = edge.voxels[1];
			tri++;

			tri->indices_[0] = edge.voxels[0];
			tri->indices_[1] = edge.voxels[2];
			tri->indices_[2] = edge.voxels[3];
			tri++;
		}

		buffer->numTriangles += 2;
	}
}

// ----------------------------------------------------------------------------

MeshBuffer* GenerateMesh(const SuperPrimitiveConfig& config)
{
	VoxelIndexTable voxelTable;
	std::vector<VoxelEdges> voxelEdges;
	std::vector<EdgeRecord> activeEdges;

	FindActiveVoxels(config, voxelTable, voxelEdges, activeEdges);

	MeshBuffer* buffer = new MeshBuffer;
	buffer->vertices = (MeshVertex*)malloc(voxelEdges.size() * sizeof(MeshVertex));
	buffer->numVertices = 0;

	GenerateVertexData(voxelEdges, activeEdges, buffer);

	buffer->triangles = (MeshTriangle*)malloc(2 * activeEdges.size() * sizeof(MeshTriangle));
	buffer->numTriangles = 0;
	GenerateTriangles(activeEdges, buffer);

	printf("mesh: %d %d\n", buffer->numVertices, buffer->numTriangles);

	return buffer;
}

// ----------------------------------------------------------------------------

SuperPrimitiveConfig ConfigForShape(const SuperPrimitiveConfig::Type& type)
{
	SuperPrimitiveConfig config;
	switch (type)
	{
		default:
		case SuperPrimitiveConfig::Cube:
			config.s = vec4(1.f);
			config.r = vec2(0.f);
			break;

		case SuperPrimitiveConfig::Cylinder:
			config.s = vec4(1.f);
			config.r = vec2(1.f, 0.f);
			break;

		case SuperPrimitiveConfig::Pill:
			config.s = vec4(1.f, 1.f, 2.f, 1.);
			config.r = vec2(1.f);
			break;

		case SuperPrimitiveConfig::Corridor:
			config.s = vec4(1.f, 1.f, 1.f, 0.25f);
			config.r = vec2(0.1f);
			break;

		case SuperPrimitiveConfig::Torus:
			config.s = vec4(1.f, 1.f, 0.25f, 0.25f);
			config.r = vec2(1.f, 0.25f);
			break;
	}

	return config;
}

// ----------------------------------------------------------------------------
