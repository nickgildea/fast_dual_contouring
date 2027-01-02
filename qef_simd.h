#ifndef		HAS_QEF_SIMD_H_BEEN_INCLUDED
#define		HAS_QEF_SIMD_H_BEEN_INCLUDED

//
// Quadric Error Function / Singluar Value Decomposition SSE2 implementation
// Public domain
//
// Input is a set of positions / vertices of a surface and the surface normals
// at these positions (i.e. Hermite data). A "best fit" position is calculated
// from these positions along with an error value.
//
// Exmaple use cases:
//   - placing a vertex inside a voxel/node for algorithms like Dual Contouring
//     (the positions and normals corresponding to edge/isosurface intersections)
//   - placing the vertex resulting from collapsing an edge when simplifying a mesh
//     (the positions and normals of the collapsed edge should be supplied)
//
// Usage:
//
// SSE registers:
//
//	__m128 position[2] = { ... };
//	__m128 normal[2] = { ... };
//	__m128 solvedPos;
//	float error = qef_solve_from_points(position, normal, 2, &solvedPos);
//
// 4D vectors:
//
//	__declspec(align(16)) float positions[2 * 4] = { ... };
//	__declspec(align(16)) float normals[2 * 4] = { ... };
//	__declspec(align(16)) float solved[4];
//	float error = qef_solve_from_points_4d(positions, normals, 2, solvedPos);
//
// 3D vectors (or struct with 3 float members, e.g. glm::vec3):
//
//	glm::vec3 positions[2] = { ... };
//	glm::vec3 normals[2] = { ... };
//	glm::vec3 solvedPos;
//	float error = qef_solve_from_points_3d(&positions[0].x, &normals[0].x, 2, &solvedPos.x);
//

#include	<stddef.h>
#include	<xmmintrin.h>
#include	<immintrin.h>

const int QEF_MAX_INPUT_COUNT = 12;

// Ideally the data would already be in SSE registers & returned in a SEE register
float qef_solve_from_points(
	const __m128* positions,
	const __m128* normals,
	const int count,
	__m128* solved_position);

// Expects 4d vectors contiguous in memory for the positions/normals
// Addresses pointed to by positions, normals and solved_position MUST be 16 byte aligned
// Writes result to 4d vector.
float qef_solve_from_points_4d(
	const float* positions,
	const float* normals,
	const int count,
	float* solved_position);

float qef_solve_from_points_4d_interleaved(
	const float* data,
	const size_t stride,
	const int count,
	float* solved_position);

// Expects 3d vectors contiguous in memory for the positions/normals
// No alignment requirements.
// Writes result to 3d vector.
float qef_solve_from_points_3d(
	const float* positions,
	const float* normals,
	const int count,
	float* solved_position);


#ifdef QEF_INCLUDE_IMPL

#ifdef _MSC_VER
#define QEF_ALIGN16 __declspec(align(16))
#else
#define QEF_ALIGN16 __attribute__((aligned(16)))
#endif

union Mat4x4
{
	float	m[4][4];
	__m128	row[4];
};

#define SVD_NUM_SWEEPS 5
const float PSUEDO_INVERSE_THRESHOLD = 0.001f;

// ----------------------------------------------------------------------------

static inline __m128 vec4_abs(const __m128& x)
{
	const __m128 mask = _mm_set1_ps(-0.f);
	return _mm_andnot_ps(mask, x);
}

// ----------------------------------------------------------------------------

static inline float vec4_dot(const __m128& a, const __m128& b)
{
	// apparently _mm_dp_ps isn't well implemented in hardware so this "basic" version is faster
	__m128 mul = _mm_mul_ps(a, b);
	__m128 s0  = _mm_shuffle_ps(mul, mul, _MM_SHUFFLE(2, 3, 0, 1));
	__m128 add = _mm_add_ps(mul, s0);
	__m128 s1  = _mm_shuffle_ps(add, add, _MM_SHUFFLE(0, 1, 2, 3));
	__m128 res = _mm_add_ps(add, s1);
	return _mm_cvtss_f32(res);
}

// ----------------------------------------------------------------------------

static inline __m128 vec4_mul_m4x4(const __m128& a, const Mat4x4& B)
{
	__m128 result = _mm_mul_ps(_mm_shuffle_ps(a, a, 0x00), B.row[0]);
	result = _mm_add_ps(result, _mm_mul_ps(_mm_shuffle_ps(a, a, 0x55), B.row[1]));
	result = _mm_add_ps(result, _mm_mul_ps(_mm_shuffle_ps(a, a, 0xaa), B.row[2]));
	result = _mm_add_ps(result, _mm_mul_ps(_mm_shuffle_ps(a, a, 0xff), B.row[3]));
	return result;
}

// ----------------------------------------------------------------------------

// Compute Givens (c, s) using scalar SSE instructions matching _mm_*_ps lane-0
// arithmetic (including hardware _mm_rsqrt_ss) without 4-lane broadcast/extract
// or data-dependent branching on tau >= 0.
static inline void givens_coeffs_sym_scalar(
	float a_pp,
	float a_pq,
	float a_qq,
	float& c_result,
	float& s_result)
{
	const __m128 pp = _mm_set_ss(a_pp);
	const __m128 pq = _mm_set_ss(a_pq);
	const __m128 qq = _mm_set_ss(a_qq);
	const __m128 one = _mm_set_ss(1.f);
	const __m128 two = _mm_set_ss(2.f);
	const __m128 zero = _mm_setzero_ps();
	const __m128 sign_mask = _mm_set_ss(-0.f);

	// tau = (a_qq - a_pp) / (2.f * a_pq);
	const __m128 tau = _mm_div_ss(_mm_sub_ss(qq, pp), _mm_mul_ss(pq, two));

	// stt = sqrt(1.f + tau * tau);
	const __m128 stt = _mm_sqrt_ss(_mm_add_ss(_mm_mul_ss(tau, tau), one));

	// tan = 1.f / ((tau >= 0.f) ? (tau + stt) : (tau - stt));
	const __m128 neg_tau = _mm_cmplt_ss(tau, zero);
	const __m128 signed_stt = _mm_xor_ps(stt, _mm_and_ps(neg_tau, sign_mask));
	const __m128 tan = _mm_div_ss(one, _mm_add_ss(tau, signed_stt));

	// c = rsqrt(1.f + tan * tan); s = tan * c;
	const __m128 c = _mm_rsqrt_ss(_mm_add_ss(one, _mm_mul_ss(tan, tan)));
	const __m128 s = _mm_mul_ss(tan, c);

	c_result = _mm_cvtss_f32(c);
	s_result = _mm_cvtss_f32(s);
}

// ----------------------------------------------------------------------------

static inline void rotate_sym_pair(
	float& a_pp,
	float& a_qq,
	float& a_pq,
	float& a_pr,
	float& a_qr,
	__m128& v_col_p,
	__m128& v_col_q)
{
	if (a_pq == 0.f)
	{
		return;
	}

	float c, s;
	givens_coeffs_sym_scalar(a_pp, a_pq, a_qq, c, s);

	const float cc = c * c;
	const float ss = s * s;
	const float mx = (2.f * c) * s * a_pq;
	const float u = a_pp;
	const float v = a_qq;
	a_pp = (cc * u - mx) + ss * v;
	a_qq = (ss * u + mx) + cc * v;
	a_pq = 0.f;

	const float pr = a_pr;
	const float qr = a_qr;
	a_pr = c * pr - s * qr;
	a_qr = s * pr + c * qr;

	const __m128 vc = _mm_set1_ps(c);
	const __m128 vs = _mm_set1_ps(s);
	const __m128 col_p = v_col_p;
	const __m128 col_q = v_col_q;
	v_col_p = _mm_sub_ps(_mm_mul_ps(vc, col_p), _mm_mul_ps(vs, col_q));
	v_col_q = _mm_add_ps(_mm_mul_ps(vs, col_p), _mm_mul_ps(vc, col_q));
}

// ----------------------------------------------------------------------------

static inline __m128 svd_invdet(const __m128& x)
{
	const __m128 ones = _mm_set1_ps(1.f);
	const __m128 tol = _mm_set1_ps(PSUEDO_INVERSE_THRESHOLD);

	__m128 abs_x = vec4_abs(x);
	__m128 one_over_x = _mm_div_ps(ones, x);
	__m128 abs_one_over_x = vec4_abs(one_over_x);
	__m128 min_abs = _mm_min_ps(abs_x, abs_one_over_x);
	__m128 cmp = _mm_cmpge_ps(min_abs, tol);
	return _mm_and_ps(cmp, one_over_x);
}

// ----------------------------------------------------------------------------

static void svd_solve_ATA_ATb(const Mat4x4& ATA, const __m128& ATb, __m128& x)
{
	float a00 = ATA.m[0][0];
	float a01 = ATA.m[0][1];
	float a02 = ATA.m[0][2];
	float a11 = ATA.m[1][1];
	float a12 = ATA.m[1][2];
	float a22 = ATA.m[2][2];

	// Keep V column-major in 3 XMM registers so Givens rotations stay in registers.
	__m128 vc0 = _mm_set_ps(0.f, 0.f, 0.f, 1.f);
	__m128 vc1 = _mm_set_ps(0.f, 0.f, 1.f, 0.f);
	__m128 vc2 = _mm_set_ps(0.f, 1.f, 0.f, 0.f);

	for (int i = 0; i < SVD_NUM_SWEEPS; ++i)
	{
		rotate_sym_pair(a00, a11, a01, a02, a12, vc0, vc1);
		rotate_sym_pair(a00, a22, a02, a01, a12, vc0, vc2);
		rotate_sym_pair(a11, a22, a12, a01, a02, vc1, vc2);
	}

	const __m128 sigma = _mm_set_ps(0.f, a22, a11, a00);
	const __m128 invdet = svd_invdet(sigma);

	// Transpose columns back to rows in registers to form V * diag(invdet) * V^T
	// in the exact dot-product order of svd_pseudoinverse.
	__m128 vr0 = vc0;
	__m128 vr1 = vc1;
	__m128 vr2 = vc2;
	__m128 vr3 = _mm_setzero_ps();
	_MM_TRANSPOSE4_PS(vr0, vr1, vr2, vr3);

	const __m128 m0 = _mm_mul_ps(vr0, invdet);
	const __m128 m1 = _mm_mul_ps(vr1, invdet);
	const __m128 m2 = _mm_mul_ps(vr2, invdet);

	Mat4x4 Vinv;
	Vinv.row[0] = _mm_set_ps(0.f, vec4_dot(m2, vr0), vec4_dot(m1, vr0), vec4_dot(m0, vr0));
	Vinv.row[1] = _mm_set_ps(0.f, vec4_dot(m2, vr1), vec4_dot(m1, vr1), vec4_dot(m0, vr1));
	Vinv.row[2] = _mm_set_ps(0.f, vec4_dot(m2, vr2), vec4_dot(m1, vr2), vec4_dot(m0, vr2));
	Vinv.row[3] = _mm_setzero_ps();

	x = vec4_mul_m4x4(ATb, Vinv);
}

// ----------------------------------------------------------------------------

void qef_simd_add(
	const __m128& p, const __m128& n,
	Mat4x4& ATA,
	__m128& ATb,
	__m128& pointaccum)
{
	__m128 nX = _mm_mul_ps(_mm_shuffle_ps(n, n, _MM_SHUFFLE(0, 0, 0, 0)), n);
	__m128 nY = _mm_mul_ps(_mm_shuffle_ps(n, n, _MM_SHUFFLE(1, 1, 1, 1)), n);
	__m128 nZ = _mm_mul_ps(_mm_shuffle_ps(n, n, _MM_SHUFFLE(2, 2, 2, 2)), n);

	ATA.row[0] = _mm_add_ps(ATA.row[0], nX);
	ATA.row[1] = _mm_add_ps(ATA.row[1], nY);
	ATA.row[2] = _mm_add_ps(ATA.row[2], nZ);

	const float d = vec4_dot(p, n);
	__m128 x = _mm_set_ps(0.f, d, d, d);
	x = _mm_mul_ps(x, n);
	ATb = _mm_add_ps(ATb, x);
	pointaccum = _mm_add_ps(pointaccum, p);
}

// ----------------------------------------------------------------------------

float qef_simd_calc_error(const Mat4x4& A, const __m128& x, const __m128& b)
{
	__m128 tmp = vec4_mul_m4x4(x, A);
	tmp = _mm_sub_ps(b, tmp);

	return vec4_dot(tmp, tmp);
}

// ----------------------------------------------------------------------------

float qef_simd_solve(
	const Mat4x4& ATA,
	const __m128& ATb,
	const __m128& pointaccum,
	__m128& x)
{
	const __m128 masspoint = _mm_div_ps(
		pointaccum,
		_mm_shuffle_ps(pointaccum, pointaccum, _MM_SHUFFLE(3, 3, 3, 3)));

	__m128 p = vec4_mul_m4x4(masspoint, ATA);
	p = _mm_sub_ps(ATb, p);

	svd_solve_ATA_ATb(ATA, p, x);

	const float error = qef_simd_calc_error(ATA, x, ATb);
	x = _mm_add_ps(x, masspoint);

	return error;
}

// ----------------------------------------------------------------------------

float qef_solve_from_points(
	const __m128* positions,
	const __m128* normals,
	const int count,
	__m128* solved_position)
{
	__m128 pointaccum = _mm_setzero_ps();
	__m128 ATb = _mm_setzero_ps();

	Mat4x4 ATA;
	ATA.row[0] = _mm_setzero_ps();
	ATA.row[1] = _mm_setzero_ps();
	ATA.row[2] = _mm_setzero_ps();
	ATA.row[3] = _mm_setzero_ps();

	for (int i = 0; i < count && i < QEF_MAX_INPUT_COUNT; i++)
	{
		qef_simd_add(positions[i], normals[i], ATA, ATb, pointaccum);
	}

	return qef_simd_solve(ATA, ATb, pointaccum, *solved_position);
}

// ----------------------------------------------------------------------------

float qef_solve_from_points_4d(
	const float* positions,
	const float* normals,
	const int count,
	float* solved_position)
{
	if (count < 2 || count > QEF_MAX_INPUT_COUNT)
	{
		solved_position[0] = solved_position[1] = solved_position[2] = solved_position[3] = 0.f;
		return 0.f;
	}

	__m128 pointaccum = _mm_setzero_ps();
	__m128 ATb = _mm_setzero_ps();

	Mat4x4 ATA;
	ATA.row[0] = _mm_setzero_ps();
	ATA.row[1] = _mm_setzero_ps();
	ATA.row[2] = _mm_setzero_ps();
	ATA.row[3] = _mm_setzero_ps();

	for (int i = 0; i < count; i++)
	{
		qef_simd_add(
			_mm_load_ps(&positions[i * 4]),
			_mm_load_ps(&normals[i * 4]),
			ATA, ATb, pointaccum);
	}

	__m128 solved;
	const float error = qef_simd_solve(ATA, ATb, pointaccum, solved);
	_mm_store_ps(solved_position, solved);
	return error;
}

// ----------------------------------------------------------------------------

float qef_solve_from_points_4d_interleaved(
	const float* data,
	const size_t stride,
	const int count,
	float* solved_position)
{
	if (count < 2 || count > QEF_MAX_INPUT_COUNT)
	{
		solved_position[0] = solved_position[1] = solved_position[2] = solved_position[3] = 0.f;
		return 0.f;
	}

	__m128 pointaccum = _mm_setzero_ps();
	__m128 ATb = _mm_setzero_ps();

	Mat4x4 ATA;
	ATA.row[0] = _mm_setzero_ps();
	ATA.row[1] = _mm_setzero_ps();
	ATA.row[2] = _mm_setzero_ps();
	ATA.row[3] = _mm_setzero_ps();

	for (int i = 0; i < count; i++)
	{
		qef_simd_add(
			_mm_load_ps(&data[(i * stride) + 0]),
			_mm_load_ps(&data[(i * stride) + 4]),
			ATA, ATb, pointaccum);
	}

	__m128 solved;
	const float error = qef_simd_solve(ATA, ATb, pointaccum, solved);
	_mm_store_ps(solved_position, solved);
	return error;
}

// ----------------------------------------------------------------------------

float qef_solve_from_points_3d(
	const float* positions,
	const float* normals,
	const int count,
	float* solved_position)
{
	if (count < 2 || count > QEF_MAX_INPUT_COUNT)
	{
		solved_position[0] = solved_position[1] = solved_position[2] = solved_position[3] = 0.f;
		return 0.f;
	}

	__m128 pointaccum = _mm_setzero_ps();
	__m128 ATb = _mm_setzero_ps();

	Mat4x4 ATA;
	ATA.row[0] = _mm_setzero_ps();
	ATA.row[1] = _mm_setzero_ps();
	ATA.row[2] = _mm_setzero_ps();
	ATA.row[3] = _mm_setzero_ps();

	for (int i = 0; i < count; i++)
	{
		const float* pos = &positions[i * 3];
		const float* nrm = &normals[i * 3];
		qef_simd_add(
			_mm_set_ps(1.f, pos[2], pos[1], pos[0]),
			_mm_set_ps(0.f, nrm[2], nrm[1], nrm[0]),
			ATA, ATb, pointaccum);
	}

	__m128 solved;
	const float error = qef_simd_solve(ATA, ATb, pointaccum, solved);

	QEF_ALIGN16 float out[4];
	_mm_store_ps(out, solved);
	solved_position[0] = out[0];
	solved_position[1] = out[1];
	solved_position[2] = out[2];
	return error;
}

#endif // QEF_INCLUDE_IMPL


#endif	//	HAS_QEF_SIMD_H_BEEN_INCLUDED
