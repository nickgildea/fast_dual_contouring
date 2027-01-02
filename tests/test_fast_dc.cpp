//
// Standalone regression tests for fast_dc.cpp and qef_simd.h
// Public Domain
//

#define QEF_INCLUDE_IMPL
#include "fast_dc.h"
#include "qef_simd.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _MSC_VER
#define TEST_ALIGN16 __declspec(align(16))
#else
#define TEST_ALIGN16 __attribute__((aligned(16)))
#endif

extern float FindIntersection(const SuperPrimitiveConfig& config, const glm::vec4& p0, const glm::vec4& p1);
extern float Density(const SuperPrimitiveConfig& config, const glm::vec4& p);

namespace {

static int g_failures = 0;

static void Expect(bool cond, const char* msg)
{
	if (!cond)
	{
		std::fprintf(stderr, "FAIL: %s\n", msg);
		g_failures++;
	}
}

static uint32_t FloatBits(float f)
{
	uint32_t u = 0;
	std::memcpy(&u, &f, sizeof(u));
	return u;
}

// Independent double-precision reference super-primitive SDF
static double RefDensityDouble(const SuperPrimitiveConfig& cfg, double x, double y, double z)
{
	const double scale = 32.0;
	const double dx = std::fabs(x / scale) - (double)cfg.s.x;
	const double dy = std::fabs(y / scale) - (double)cfg.s.y;
	const double dz = std::fabs(z / scale) - (double)cfg.s.z;
	const double ax = std::max(dx + (double)cfg.r.x, 0.0);
	const double ay = std::max(dy + (double)cfg.r.x, 0.0);
	double q = std::hypot(ax, ay) + std::min(-(double)cfg.r.x, std::max(dx, dy));
	q = std::fabs(q + (double)cfg.s.w) - (double)cfg.s.w;
	const double bx = std::max(q + (double)cfg.r.y, 0.0);
	const double bz = std::max(dz + (double)cfg.r.y, 0.0);
	return (std::hypot(bx, bz) + std::min(-(double)cfg.r.y, std::max(q, dz))) * scale;
}

// Reference scalar FindIntersection using Density directly
static float RefFindIntersectionScalar(const SuperPrimitiveConfig& config, const glm::vec4& p0, const glm::vec4& p1)
{
	float minValue = 1e30f;
	float currentT = 0.f;
	float t = 0.f;
	for (int i = 0; i < 16; ++i)
	{
		const glm::vec4 p = glm::mix(p0, p1, currentT);
		const float d = std::fabs(Density(config, p));
		if (d < minValue)
		{
			t = currentT;
			minValue = d;
		}
		currentT += 1.f / 16.f;
	}
	return t;
}

static void FreeMesh(MeshBuffer* buf)
{
	if (!buf) return;
	free(buf->vertices);
	free(buf->triangles);
	delete buf;
}

static void TestShapes()
{
	struct Case
	{
		const char* name;
		SuperPrimitiveConfig cfg;
		int expectedVerts;
		int expectedTris;
		double maxSdfErr;
	};

	SuperPrimitiveConfig thinShell;
	thinShell.s = glm::vec4(1.2f, 0.9f, 1.1f, 0.12f);
	thinShell.r = glm::vec2(0.2f, 0.15f);

	SuperPrimitiveConfig largeNear;
	largeNear.s = glm::vec4(1.75f, 1.75f, 1.75f, 0.4f);
	largeNear.r = glm::vec2(0.3f, 0.3f);

	SuperPrimitiveConfig tiny;
	tiny.s = glm::vec4(0.15f, 0.15f, 0.15f, 0.05f);
	tiny.r = glm::vec2(0.05f, 0.05f);

	SuperPrimitiveConfig empty;
	empty.s = glm::vec4(0.f);
	empty.r = glm::vec2(0.f);

	SuperPrimitiveConfig negRy;
	negRy.s = glm::vec4(1.0f, 1.0f, 1.0f, 0.2f);
	negRy.r = glm::vec2(0.2f, -0.1f);

	SuperPrimitiveConfig negRx;
	negRx.s = glm::vec4(1.0f, 0.8f, 0.9f, 0.3f);
	negRx.r = glm::vec2(-0.15f, 0.1f);

	SuperPrimitiveConfig z128Hit;
	z128Hit.s = glm::vec4(0.5f, 0.5f, 2.1f, 0.2f);
	z128Hit.r = glm::vec2(0.1f, 0.1f);

	const Case cases[] =
	{
		{ "Cube",      ConfigForShape(SuperPrimitiveConfig::Cube),     23816,  47628, 0.10 },
		{ "Cylinder",  ConfigForShape(SuperPrimitiveConfig::Cylinder), 22288,  44572, 0.10 },
		{ "Pill",      ConfigForShape(SuperPrimitiveConfig::Pill),     35360,  70716, 0.10 },
		{ "Corridor",  ConfigForShape(SuperPrimitiveConfig::Corridor), 29952,  59904, 0.15 },
		{ "Torus",     ConfigForShape(SuperPrimitiveConfig::Torus),    10576,  21152, 0.10 },
		{ "ThinShell", thinShell,                                      36888,  73792, 0.18 },
		{ "LargeNear", largeNear,                                      93536, 187072, 0.10 },
		{ "Tiny",      tiny,                                             576,   1152, 0.18 },
		{ "Empty",     empty,                                              0,      0, 0.01 },
		{ "NegRy",     negRy,                                          30576,  61152, 0.10 },
		{ "NegRx",     negRx,                                          23112,  46224, 0.10 },
		{ "Z128Hit",   z128Hit,                                        19608,  38912, 0.15 },
	};

	for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c)
	{
		const Case& tc = cases[c];
		MeshBuffer* buf = GenerateMesh(tc.cfg);
		Expect(buf != nullptr, tc.name);
		if (buf->numVertices != tc.expectedVerts || buf->numTriangles != tc.expectedTris)
		{
			std::fprintf(stderr, "FAIL %s: verts=%d (exp %d), tris=%d (exp %d)\n",
				tc.name, buf->numVertices, tc.expectedVerts, buf->numTriangles, tc.expectedTris);
			g_failures++;
		}

		double maxSdf = 0.0;
		bool allFinite = true;
		bool allIndexValid = true;
		double normalLenErr = 0.0;
		for (int i = 0; i < buf->numVertices; ++i)
		{
			const glm::vec4& v = buf->vertices[i].xyz;
			const glm::vec4& n = buf->vertices[i].normal;
			if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z) ||
			    !std::isfinite(n.x) || !std::isfinite(n.y) || !std::isfinite(n.z))
			{
				allFinite = false;
			}
			const double sd = std::fabs(RefDensityDouble(tc.cfg, v.x, v.y, v.z));
			if (sd > maxSdf) maxSdf = sd;
			const double nl = std::sqrt((double)n.x * n.x + (double)n.y * n.y + (double)n.z * n.z);
			if (nl < 0.2 || nl > 1.05) normalLenErr = std::max(normalLenErr, std::fabs(1.0 - nl));
		}
		for (int i = 0; i < buf->numTriangles; ++i)
		{
			const int* idx = buf->triangles[i].indices_;
			for (int k = 0; k < 3; ++k)
			{
				if (idx[k] < 0 || idx[k] >= buf->numVertices) allIndexValid = false;
			}
			if (idx[0] == idx[1] || idx[1] == idx[2] || idx[0] == idx[2]) allIndexValid = false;
		}
		// Check dominant triangle orientation against outward vertex normals
		// (catches flipped winding bit immediately while allowing minor DC sharp-corner slivers)
		int posWinding = 0, negWinding = 0;
		for (int i = 0; i < buf->numTriangles; ++i)
		{
			const glm::vec3 a(buf->vertices[buf->triangles[i].indices_[0]].xyz);
			const glm::vec3 b(buf->vertices[buf->triangles[i].indices_[1]].xyz);
			const glm::vec3 d(buf->vertices[buf->triangles[i].indices_[2]].xyz);
			const glm::vec3 fn = glm::cross(b - a, d - a);
			const glm::vec3 vn = glm::vec3(
				buf->vertices[buf->triangles[i].indices_[0]].normal +
				buf->vertices[buf->triangles[i].indices_[1]].normal +
				buf->vertices[buf->triangles[i].indices_[2]].normal);
			const float dp = glm::dot(fn, vn);
			if (dp > 1e-4f) posWinding++;
			else if (dp < -1e-4f) negWinding++;
		}
		Expect(allFinite, "all vertices/normals finite");
		Expect(allIndexValid, "all triangle indices valid");
		Expect(maxSdf <= tc.maxSdfErr, "vertex positions lie on zero isosurface");
		Expect(normalLenErr == 0.0, "vertex normals well-formed");
		if (buf->numTriangles > 0)
		{
			Expect(posWinding > negWinding * 2, "dominant triangle winding matches outward normals");
		}

		// Verify FindIntersection matches scalar reference bit-for-bit on sample crossing edges
		const glm::vec4 p0(-32.f, 0.f, 0.f, 1.f);
		const glm::vec4 p1(-31.f, 0.f, 0.f, 1.f);
		const float tFast = FindIntersection(tc.cfg, p0, p1);
		const float tRef = RefFindIntersectionScalar(tc.cfg, p0, p1);
		Expect(FloatBits(tFast) == FloatBits(tRef), "FindIntersection bit-exact with scalar");

		FreeMesh(buf);
	}
}

static void TestQefSolver()
{
	// 1. Out-of-range counts return zero
	{
		TEST_ALIGN16 float pos[16] = { 1.f, 2.f, 3.f, 1.f };
		TEST_ALIGN16 float nrm[16] = { 1.f, 0.f, 0.f, 0.f };
		TEST_ALIGN16 float out[4] = { 9.f, 9.f, 9.f, 9.f };
		float e0 = qef_solve_from_points_4d(pos, nrm, 1, out);
		Expect(e0 == 0.f && out[0] == 0.f && out[1] == 0.f && out[2] == 0.f, "count=1 returns 0");
		float e1 = qef_solve_from_points_4d(pos, nrm, 13, out);
		Expect(e1 == 0.f && out[0] == 0.f && out[1] == 0.f && out[2] == 0.f, "count=13 returns 0");
	}

	// 2. Exact 3-plane corner intersection (non-axis-aligned, forces full Jacobi SVD)
	{
		// 3 planes meeting at (2.5, -1.25, 3.75)
		const float cx = 2.5f, cy = -1.25f, cz = 3.75f;
		const float rawN[3][3] = {
			{  0.8f,  0.6f,  0.0f },
			{ -0.48f, 0.64f, 0.6f },
			{  0.36f, -0.48f, 0.8f },
		};
		TEST_ALIGN16 float pos[3 * 4];
		TEST_ALIGN16 float nrm[3 * 4];
		TEST_ALIGN16 float inter[3 * 8];
		float pos3[3 * 3], nrm3[3 * 3];
		for (int i = 0; i < 3; ++i)
		{
			// Offset each point along a tangent perpendicular to rawN[i]
			const float tx = -rawN[i][1], ty = rawN[i][0], tz = 0.f;
			const float k = 0.3f * (float)(i + 1);
			pos[i * 4 + 0] = cx + k * tx;
			pos[i * 4 + 1] = cy + k * ty;
			pos[i * 4 + 2] = cz + k * tz;
			pos[i * 4 + 3] = 1.f;
			nrm[i * 4 + 0] = rawN[i][0];
			nrm[i * 4 + 1] = rawN[i][1];
			nrm[i * 4 + 2] = rawN[i][2];
			nrm[i * 4 + 3] = 0.f;
			for (int j = 0; j < 4; ++j)
			{
				inter[i * 8 + j] = pos[i * 4 + j];
				inter[i * 8 + 4 + j] = nrm[i * 4 + j];
			}
			for (int j = 0; j < 3; ++j)
			{
				pos3[i * 3 + j] = pos[i * 4 + j];
				nrm3[i * 3 + j] = nrm[i * 4 + j];
			}
		}

		TEST_ALIGN16 float out4[4] = {};
		TEST_ALIGN16 float outI[4] = {};
		float out3[4] = {};
		const float e4 = qef_solve_from_points_4d(pos, nrm, 3, out4);
		const float eI = qef_solve_from_points_4d_interleaved(inter, 8, 3, outI);
		const float e3 = qef_solve_from_points_3d(pos3, nrm3, 3, out3);

		Expect(std::fabs(out4[0] - cx) < 1e-3f && std::fabs(out4[1] - cy) < 1e-3f && std::fabs(out4[2] - cz) < 1e-3f,
			"rotated 3-plane corner solved accurately");
		Expect(FloatBits(e4) == FloatBits(eI) && FloatBits(e4) == FloatBits(e3), "4d/interleaved/3d error identical");
		Expect(FloatBits(out4[0]) == FloatBits(outI[0]) && FloatBits(out4[1]) == FloatBits(outI[1]) && FloatBits(out4[2]) == FloatBits(outI[2]),
			"4d/interleaved position bit-exact");
		Expect(FloatBits(out4[0]) == FloatBits(out3[0]) && FloatBits(out4[1]) == FloatBits(out3[1]) && FloatBits(out4[2]) == FloatBits(out3[2]),
			"4d/3d position bit-exact");
		Expect(e4 >= 0.f && std::isfinite(e4), "error finite and non-negative");
	}

	// 3. Negative tau branch test (a_qq < a_pp with non-zero off-diagonal)
	{
		TEST_ALIGN16 float pos[4 * 4] = {
			1.f, 0.f, 0.f, 1.f,
			1.f, 1.f, 0.f, 1.f,
			0.f, 2.f, 0.f, 1.f,
			0.f, 0.f, 1.f, 1.f,
		};
		TEST_ALIGN16 float nrm[4 * 4] = {
			0.95f, 0.3122499f, 0.f, 0.f,
			0.95f, 0.3122499f, 0.f, 0.f,
			0.95f, -0.3122499f, 0.f, 0.f,
			0.0f,  0.1f, 0.9949874f, 0.f,
		};
		TEST_ALIGN16 float out[4] = {};
		const float err = qef_solve_from_points_4d(pos, nrm, 4, out);
		// Verify full-rank normal equation residual A^T A * out ≈ A^T b (catches tau<0 sign bugs)
		double A[3][3] = {};
		double b[3] = {};
		for (int i = 0; i < 4; ++i)
		{
			const double n[3] = { nrm[i * 4 + 0], nrm[i * 4 + 1], nrm[i * 4 + 2] };
			const double d = pos[i * 4 + 0] * n[0] + pos[i * 4 + 1] * n[1] + pos[i * 4 + 2] * n[2];
			for (int r = 0; r < 3; ++r)
			{
				b[r] += d * n[r];
				for (int c = 0; c < 3; ++c) A[r][c] += n[r] * n[c];
			}
		}
		double maxNormalEqErr = 0.0;
		for (int r = 0; r < 3; ++r)
		{
			const double ax = A[r][0] * out[0] + A[r][1] * out[1] + A[r][2] * out[2];
			maxNormalEqErr = std::max(maxNormalEqErr, std::fabs(ax - b[r]));
		}
		Expect(std::isfinite(err) && std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]),
			"negative-tau solve finite");
		Expect(maxNormalEqErr < 5e-3, "negative-tau solve satisfies normal equations");
	}

	// 4. Rank-1 parallel planes (singular ATA -> pseudoinverse clips small singular values)
	{
		TEST_ALIGN16 float pos[2 * 4] = { 0.f, 0.f, 0.f, 1.f,  4.f, 2.f, 0.f, 1.f };
		TEST_ALIGN16 float nrm[2 * 4] = { 0.f, 0.f, 1.f, 0.f,  0.f, 0.f, 1.f, 0.f };
		TEST_ALIGN16 float out[4] = {};
		const float err = qef_solve_from_points_4d(pos, nrm, 2, out);
		Expect(std::fabs(out[0] - 2.f) < 1e-4f && std::fabs(out[1] - 1.f) < 1e-4f && std::fabs(out[2]) < 1e-4f,
			"rank-1 parallel planes stay at masspoint on plane");
		Expect(err < 1e-5f, "rank-1 parallel planes error near 0");
	}

	// 5. Threshold guard around PSUEDO_INVERSE_THRESHOLD = 0.001f
	{
		TEST_ALIGN16 float pos[2 * 4] = { 1.f, 2.f, 3.f, 1.f,  -1.f, 2.f, 3.f, 1.f };
		TEST_ALIGN16 float nrm[2 * 4] = { 1e-3f, 0.f, 0.f, 0.f,  1e-3f, 0.f, 0.f, 0.f };
		TEST_ALIGN16 float out[4] = {};
		const float err = qef_solve_from_points_4d(pos, nrm, 2, out);
		// ATA_00 = 2e-6 < 0.001 -> clipped to 0 so solution equals masspoint (0, 2, 3)
		Expect(std::fabs(out[0]) < 1e-5f && std::fabs(out[1] - 2.f) < 1e-5f && std::fabs(out[2] - 3.f) < 1e-5f,
			"sub-threshold singular value clipped to masspoint");
		Expect(std::isfinite(err), "sub-threshold error finite");
	}
}

} // namespace

int main()
{
	TestShapes();
	TestQefSolver();
	if (g_failures == 0)
	{
		std::printf("ALL TESTS PASSED\n");
		return 0;
	}
	std::fprintf(stderr, "FAILED with %d errors\n", g_failures);
	return 1;
}
