import jax
import jax.numpy as jnp

from platoltl.utils.rotation import (
    geodesic_angle,
    matrix_to_quat,
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_to_matrix,
    quat_to_rpy,
    quat_to_sixd,
    rpy_to_matrix,
    rpy_to_quat,
    so3_exp,
)

IDENTITY_QUAT = jnp.array([1.0, 0.0, 0.0, 0.0])


def _skew(w):
    return jnp.array(
        [
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0],
        ]
    )


# --- quaternion algebra ---------------------------------------------------


def test_quat_normalize_unit():
    q = jnp.array([1.0, 2.0, 3.0, 4.0])
    qn = quat_normalize(q)
    assert jnp.allclose(jnp.linalg.norm(qn), 1.0)


def test_rpy_to_quat_is_unit():
    key = jax.random.PRNGKey(0)
    rpy = jax.random.uniform(key, (50, 3), minval=-jnp.pi, maxval=jnp.pi)
    q = jax.vmap(rpy_to_quat)(rpy)
    assert jnp.allclose(jnp.linalg.norm(q, axis=-1), 1.0, atol=1e-6)


def test_quat_mul_identity():
    q = quat_normalize(jnp.array([0.3, -0.5, 0.7, 0.1]))
    assert jnp.allclose(quat_mul(q, IDENTITY_QUAT), q, atol=1e-6)
    assert jnp.allclose(quat_mul(IDENTITY_QUAT, q), q, atol=1e-6)


def test_quat_conj_inverse():
    q = quat_normalize(jnp.array([0.3, -0.5, 0.7, 0.1]))
    prod = quat_mul(q, quat_conj(q))
    assert jnp.allclose(prod, IDENTITY_QUAT, atol=1e-6)


# --- rotation matrices ----------------------------------------------------


def test_rpy_to_matrix_known_axis_rotations():
    # Rz(90) maps x -> y
    rz = rpy_to_matrix(jnp.array([0.0, 0.0, jnp.pi / 2]))
    assert jnp.allclose(
        rz @ jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0]), atol=1e-6
    )
    # Ry(90) maps z -> x
    ry = rpy_to_matrix(jnp.array([0.0, jnp.pi / 2, 0.0]))
    assert jnp.allclose(
        ry @ jnp.array([0.0, 0.0, 1.0]), jnp.array([1.0, 0.0, 0.0]), atol=1e-6
    )
    # Rx(90) maps y -> z
    rx = rpy_to_matrix(jnp.array([jnp.pi / 2, 0.0, 0.0]))
    assert jnp.allclose(
        rx @ jnp.array([0.0, 1.0, 0.0]), jnp.array([0.0, 0.0, 1.0]), atol=1e-6
    )


def test_quat_to_matrix_is_special_orthogonal():
    key = jax.random.PRNGKey(1)
    rpy = jax.random.uniform(key, (20, 3), minval=-jnp.pi, maxval=jnp.pi)
    r = jax.vmap(rpy_to_matrix)(rpy)
    eye = jnp.broadcast_to(jnp.eye(3), r.shape)
    assert jnp.allclose(jnp.matmul(r, jnp.swapaxes(r, -1, -2)), eye, atol=1e-5)
    dets = jnp.linalg.det(r)
    assert jnp.allclose(dets, 1.0, atol=1e-5)


def test_rpy_to_matrix_matches_quat_path():
    key = jax.random.PRNGKey(2)
    rpy = jax.random.uniform(key, (20, 3), minval=-jnp.pi, maxval=jnp.pi)
    via_matrix = jax.vmap(rpy_to_matrix)(rpy)
    via_quat = jax.vmap(lambda r: quat_to_matrix(rpy_to_quat(r)))(rpy)
    assert jnp.allclose(via_matrix, via_quat, atol=1e-6)


def test_quat_to_sixd_shape_and_orthonormal():
    q = rpy_to_quat(jnp.array([0.4, -0.7, 1.2]))
    sixd = quat_to_sixd(q)
    assert sixd.shape == (6,)
    assert jnp.all(jnp.abs(sixd) <= 1.0 + 1e-6)
    col0, col1 = sixd[:3], sixd[3:]
    assert jnp.allclose(jnp.linalg.norm(col0), 1.0, atol=1e-6)
    assert jnp.allclose(jnp.linalg.norm(col1), 1.0, atol=1e-6)
    assert jnp.allclose(jnp.dot(col0, col1), 0.0, atol=1e-6)


# --- so3_exp --------------------------------------------------------------


def test_so3_exp_matches_axis_rpy():
    # Rotation vector of magnitude pi/2 about z == qz(pi/2) == rpy(0,0,pi/2)
    q_exp = so3_exp(jnp.array([0.0, 0.0, jnp.pi / 2]))
    q_rpy = rpy_to_quat(jnp.array([0.0, 0.0, jnp.pi / 2]))
    assert jnp.allclose(geodesic_angle(q_exp, q_rpy), 0.0, atol=1e-6)


def test_so3_exp_small_angle_no_nan():
    omega = jnp.array([1e-12, -1e-12, 0.0])
    q = so3_exp(omega)
    assert jnp.all(jnp.isfinite(q))
    assert jnp.allclose(geodesic_angle(q, IDENTITY_QUAT), 0.0, atol=1e-6)


def test_so3_exp_small_angle_grad_finite():
    # double-where guard must keep grads finite at omega = 0
    def loss(omega):
        return geodesic_angle(so3_exp(omega), IDENTITY_QUAT)

    g = jax.grad(loss)(jnp.zeros(3))
    assert jnp.all(jnp.isfinite(g))


def test_so3_exp_compose_equals_angle_sum():
    # N small steps about a fixed axis == one big step (same axis commutes)
    axis = jnp.array([0.0, 0.0, 1.0])
    dt = 0.01
    omega = axis * 1.3  # rad/s about z
    q = IDENTITY_QUAT
    for _ in range(50):
        q = quat_mul(q, so3_exp(omega * dt))
    q_single = so3_exp(omega * dt * 50)
    assert jnp.allclose(geodesic_angle(q, q_single), 0.0, atol=1e-5)


def test_so3_exp_finite_difference_body_frame():
    # Body-frame update q <- q (x) Exp(w dt) implies dR/dt = R @ skew(w).
    q0 = rpy_to_quat(jnp.array([0.3, -0.4, 0.9]))
    omega = jnp.array([0.5, -0.2, 0.7])
    dt = 1e-4
    r0 = quat_to_matrix(q0)
    r1 = quat_to_matrix(quat_mul(q0, so3_exp(omega * dt)))
    fd = (r1 - r0) / dt
    analytic = r0 @ _skew(omega)
    assert jnp.allclose(fd, analytic, atol=1e-3)


# --- geodesic_angle -------------------------------------------------------


def test_geodesic_angle_self_is_zero():
    q = rpy_to_quat(jnp.array([0.4, -0.7, 1.2]))
    assert jnp.allclose(geodesic_angle(q, q), 0.0, atol=1e-6)


def test_geodesic_angle_symmetric():
    a = rpy_to_quat(jnp.array([0.4, -0.7, 1.2]))
    b = rpy_to_quat(jnp.array([-1.1, 0.3, 0.5]))
    assert jnp.allclose(geodesic_angle(a, b), geodesic_angle(b, a), atol=1e-6)


def test_geodesic_angle_double_cover():
    q = rpy_to_quat(jnp.array([0.4, -0.7, 1.2]))
    assert jnp.allclose(geodesic_angle(q, -q), 0.0, atol=1e-6)


# Slack for float32 round-trips through quat -> dot -> arccos, whose derivative blows up
# at the endpoints; the assertions are about the closed range [0, pi], not about precision.
_RANGE_SLACK = 1e-6
# The seam test compares two orientations 2e-4 rad apart; anything of that order proves the
# geodesic metric closed the seam, and only a Euclidean-in-RPY answer (~2*pi) could fail it.
_SEAM_TOL = 1e-3


def test_geodesic_angle_range():
    key = jax.random.PRNGKey(3)
    rpy = jax.random.uniform(key, (100, 2, 3), minval=-jnp.pi, maxval=jnp.pi)
    q = jax.vmap(jax.vmap(rpy_to_quat))(rpy)
    ang = geodesic_angle(q[:, 0], q[:, 1])
    assert jnp.all(ang >= -_RANGE_SLACK)
    assert jnp.all(ang <= jnp.pi + _RANGE_SLACK)


def test_geodesic_angle_known_yaw():
    a = rpy_to_quat(jnp.array([0.0, 0.0, 0.0]))
    b = rpy_to_quat(jnp.array([0.0, 0.0, 0.5]))
    assert jnp.allclose(geodesic_angle(a, b), 0.5, atol=1e-6)


def test_geodesic_angle_seam_is_continuous():
    # The whole design motivation: yaw +pi and -pi are the SAME orientation,
    # Euclidean-in-RPY would call them ~2pi apart, geodesic must be ~0.
    a = rpy_to_quat(jnp.array([0.0, 0.0, jnp.pi - 1e-4]))
    b = rpy_to_quat(jnp.array([0.0, 0.0, -jnp.pi + 1e-4]))
    assert geodesic_angle(a, b) < _SEAM_TOL


# --- batching -------------------------------------------------------------


def test_functions_broadcast_over_batch():
    key = jax.random.PRNGKey(4)
    rpy = jax.random.uniform(key, (7, 3), minval=-jnp.pi, maxval=jnp.pi)
    q_batched = rpy_to_quat(rpy)
    q_looped = jnp.stack([rpy_to_quat(r) for r in rpy])
    assert q_batched.shape == (7, 4)
    assert jnp.allclose(q_batched, q_looped, atol=1e-6)
    assert quat_to_matrix(q_batched).shape == (7, 3, 3)
    assert quat_to_sixd(q_batched).shape == (7, 6)
    assert geodesic_angle(q_batched, q_batched).shape == (7,)


# --- matrix_to_quat -------------------------------------------------------


def test_matrix_to_quat_inverts_quat_to_matrix():
    # Round-trip R -> q -> R recovers the matrix exactly (no double-cover issue
    # on the matrix side).
    key = jax.random.PRNGKey(20)
    rpy = jax.random.uniform(key, (32, 3), minval=-jnp.pi, maxval=jnp.pi)
    r = quat_to_matrix(rpy_to_quat(rpy))
    r_rt = quat_to_matrix(matrix_to_quat(r))
    assert jnp.allclose(r, r_rt, atol=1e-5)


def test_matrix_to_quat_recovers_quat_up_to_sign():
    # q -> R -> q' recovers q up to the ±q double cover ⇒ geodesic angle ~0.
    key = jax.random.PRNGKey(21)
    q = quat_normalize(jax.random.normal(key, (32, 4)))
    q_rt = matrix_to_quat(quat_to_matrix(q))
    assert jnp.allclose(geodesic_angle(q, q_rt), 0.0, atol=1e-4)


def test_matrix_to_quat_identity():
    q = matrix_to_quat(jnp.eye(3))
    assert jnp.allclose(
        geodesic_angle(q, jnp.array([1.0, 0.0, 0.0, 0.0])), 0.0, atol=1e-5
    )


def test_matrix_to_quat_all_four_branches():
    # Exercise each Shepperd branch: 180° rotations about x/y/z make a single
    # off-w component dominant (t1/t2/t3 largest), identity makes t0 largest.
    for rpy in [
        [0.0, 0.0, 0.0],
        [jnp.pi, 0.0, 0.0],
        [0.0, jnp.pi, 0.0],
        [0.0, 0.0, jnp.pi],
    ]:
        q = rpy_to_quat(jnp.array(rpy))
        r = quat_to_matrix(q)
        assert jnp.allclose(geodesic_angle(q, matrix_to_quat(r)), 0.0, atol=1e-4)


def test_matrix_to_quat_is_unit_norm():
    key = jax.random.PRNGKey(22)
    q = quat_normalize(jax.random.normal(key, (16, 4)))
    out = matrix_to_quat(quat_to_matrix(q))
    norms = jnp.linalg.norm(out, axis=-1)
    assert jnp.allclose(norms, 1.0, atol=1e-5)


def test_quat_to_rpy_inverts_rpy_to_quat():
    # quat_to_rpy is the inverse of rpy_to_quat on SO(3): the recovered RPY round-trips
    # back to the same rotation (geodesic distance ~0), including across the full
    # [-π, π]³ RPY range (gimbal split is ambiguous but the rotation is preserved).
    rpy = jax.random.uniform(
        jax.random.PRNGKey(0), (4096, 3), minval=-jnp.pi, maxval=jnp.pi
    )
    q = jax.vmap(rpy_to_quat)(rpy)
    q_round = jax.vmap(lambda r: rpy_to_quat(quat_to_rpy(r)))(q)
    rpy_roundtrip_atol = 1e-2
    assert jnp.max(jax.vmap(geodesic_angle)(q, q_round)) < rpy_roundtrip_atol


def test_quat_to_rpy_identity_is_zero():
    rpy = quat_to_rpy(IDENTITY_QUAT)
    assert jnp.allclose(rpy, jnp.zeros(3), atol=1e-6)
