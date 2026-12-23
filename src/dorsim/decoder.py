import itertools
from functools import lru_cache

import numpy as np
import scipy.special

from .circuit import Circuit
from .pauli import CLIFFORD_GATES
from .pauli_frame import PauliFrame
from .tableau_sim import TableauSim
from .stab_code import CSSCode, StabilizerCode, get_c4c6_code, get_steane_code


class KnillDecoder:
    """Decode CSS C4/C6 measurement flips in the supplied logical basis.

    ``basis`` names the measurement basis, not the error component. Change
    base code definitions before concatenating so the code tree is consistent.
    """
    ERASURE = -1

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _measurement_matrices(code: CSSCode, basis: str) -> tuple[np.ndarray, np.ndarray]:
        if basis == "Z":
            check = code.stabilizers[:, code.n :]
            logical = code.get_lz()
        elif basis == "X":
            check = code.stabilizers[:, : code.n]
            logical = code.get_lx()
        else:
            raise ValueError("basis must be 'X' or 'Z'")
        return check[np.any(check, axis=1)].astype(np.uint8), logical.astype(np.uint8)

    def _decode_leaf(self, measurement_flips: np.ndarray, code: CSSCode, basis: str) -> np.ndarray:
        m = np.asarray(measurement_flips, dtype=np.uint8)
        assert m.ndim == 2 and m.shape[1] == code.n and code.k == 2
        check, operators = self._measurement_matrices(code, basis)
        logical = ((m @ operators.T) % 2).astype(np.int8)
        logical[np.any((m @ check.T) % 2, axis=1)] = self.ERASURE
        return logical

    def decode_qp(
        self, measurement_flips: np.ndarray, code: CSSCode | None = None, *, basis: str = "Z"
    ) -> np.ndarray:
        code = CSSCode.qp() if code is None else code
        assert code.n == 2
        return self._decode_leaf(measurement_flips, code, basis)

    def decode_c4(
        self, measurement_flips: np.ndarray, code: CSSCode | None = None, *, basis: str = "Z"
    ) -> np.ndarray:
        code = CSSCode.c4() if code is None else code
        assert code.n == 4
        return self._decode_leaf(measurement_flips, code, basis)

    def decode_c6_children(
        self, child_logicals: np.ndarray, code: CSSCode | None = None, *, basis: str = "Z"
    ) -> np.ndarray:
        code = CSSCode.c6() if code is None else code
        assert code.n == 6 and code.k == 2
        check, operators = self._measurement_matrices(code, basis)
        d = np.asarray(child_logicals, dtype=np.int8).copy()
        assert d.ndim == 3 and d.shape[1:] == (3, 2)
        shots = d.shape[0]
        logical = np.full((shots, 2), self.ERASURE, dtype=np.int8)
        erased = np.any(d == self.ERASURE, axis=2)
        erasure_count = erased.sum(axis=1)

        one = erasure_count == 1
        keep = erasure_count == 0
        assignments = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int8)
        for erased_child in range(3):
            mask = one & erased[:, erased_child]
            if not np.any(mask):
                continue
            known = d[mask].reshape(-1, 6)
            start = 2 * erased_child
            known[:, start : start + 2] = 0
            syndrome = (known @ check.T) % 2
            assignment_syndromes = (assignments @ check[:, start : start + 2].T) % 2
            matches = np.all(syndrome[:, None, :] == assignment_syndromes[None, :, :], axis=2)
            unique = matches.sum(axis=1) == 1
            d[mask, erased_child] = assignments[np.argmax(matches, axis=1)]
            keep[mask] = unique

        bits = d.reshape(shots, 6)
        keep &= np.all((bits @ check.T) % 2 == 0, axis=1)
        logical[keep] = (bits[keep] @ operators.T) % 2
        return logical

    def decode_code(
        self,
        measurement_flips: np.ndarray,
        code: CSSCode,
        final: bool = False,
        *,
        basis: str = "Z",
    ) -> np.ndarray:
        m = np.asarray(measurement_flips, dtype=np.uint8)
        assert m.ndim == 2 and m.shape[1] == code.n
        if code.name == "Qp" and not code.children:
            logical = self.decode_qp(m, code, basis=basis)
        elif code.name == "C4" and not code.children:
            logical = self.decode_c4(m, code, basis=basis)
        elif code.name == "C6" and not code.children:
            logical = self.decode_c6_children(m.reshape(m.shape[0], 3, 2), code, basis=basis)
        else:
            assert len(code.children) == 3
            child_results = []
            offset = 0
            for child in code.children:
                child_results.append(
                    self.decode_code(m[:, offset : offset + child.n], child, basis=basis)
                )
                offset += child.n
            child_logicals = np.stack(child_results, axis=1)
            logical = self.decode_c6_children(child_logicals, code.parent, basis=basis)

        if final: # 0/1 for 50/50 probability
            erased = np.all(logical == self.ERASURE, axis=1)
            logical[erased] = self.rng.integers(0, 2, size=(erased.sum(), 2))
            logical = logical.astype(np.uint8)
        return logical

    def decode_c4c6(
        self, measurement_flips: np.ndarray, level: int, *, basis: str = "Z"
    ) -> np.ndarray:
        m = np.asarray(measurement_flips, dtype=np.uint8)
        code = get_c4c6_code(level)
        assert m.shape[1] == code.n
        return self.decode_code(m, code, final=True, basis=basis)


def _bits_to_index(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8)
    weights = (1 << np.arange(bits.shape[-1] - 1, -1, -1, dtype=np.int64))
    return (bits.astype(np.int64) * weights).sum(axis=-1)


def _index_to_bits(indices: np.ndarray, bit_count: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    shifts = np.arange(bit_count - 1, -1, -1, dtype=np.int64)
    return ((indices[..., None] >> shifts) & 1).astype(np.uint8)


class PoulinDecoder:
    """Soft-decode one CSS error component through a concatenation tree."""

    def __init__(self, XZ: str, code: CSSCode, p: float = 0.01):
        assert 0 < p < 1
        assert XZ in {"X", "Z"}
        self.p = float(p)
        self.XZ = XZ
        self.code = code
        self.check, self.decode_logical = self._side_matrices_for_code(code)
        self.decode_check = self.check
        self._table_cache = {}

    def set_physical_rate(self, p: float) -> None:
        assert 0 < p < 1
        self.p = float(p)
        self._table_cache = {}

    def decode(self, syndrome: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        return self.decode_syndrome(syndrome)

    def decode_syndrome(self, syndrome: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        s = np.asarray(syndrome, dtype=np.uint8)
        assert s.ndim == 2 and s.shape[1] == self.check.shape[0]

        log_prob, recovery_options = self._decode_syndrome_node(s, self.code)
        best_logical = np.argmax(log_prob, axis=1)
        recovery = recovery_options[np.arange(s.shape[0]), best_logical].astype(np.uint8)
        return recovery, {-1: log_prob}

    def decode_measurement(self, measurement_flips: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        m = np.asarray(measurement_flips, dtype=np.uint8)
        assert m.ndim == 2 and m.shape[1] == self.code.n
        syndrome = (m @ self.check.T) % 2
        recovery, prob = self.decode_syndrome(syndrome)
        return recovery, prob

    def decode_code(
        self,
        measurement_flips: np.ndarray,
        code: CSSCode | None = None,
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        if code is not None and code is not self.code:
            return PoulinDecoder(self.XZ, code, self.p).decode_measurement(measurement_flips)
        return self.decode_measurement(measurement_flips)

    def decode_c4c6(self, measurement_flips, level):
        return self.decode_code(measurement_flips, get_c4c6_code(level))

    def decode_steane(self, measurement_flips: np.ndarray, level: int) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        return self.decode_code(measurement_flips, get_steane_code(level))

    def _decode_syndrome_node(self, syndrome: np.ndarray, code: CSSCode) -> tuple[np.ndarray, np.ndarray]:
        if not code.children:
            data = self._local_table(code)
            syn = _bits_to_index(syndrome)
            log_prob = data["prob"][syn]
            recovery_options = data["recovery"][syn]
            return log_prob, recovery_options

        data = self._local_table(code.parent)
        parent_width = data["check"].shape[0]
        child_probs = []
        child_recoveries = []
        child_offset = 0
        for child in code.children:
            child_width = self._syndrome_width(child)
            prob, recovery_options = self._decode_syndrome_node(
                syndrome[:, child_offset : child_offset + child_width],
                child,
            )
            child_probs.append(prob)
            child_recoveries.append(recovery_options)
            child_offset += child_width
        parent_syndrome = syndrome[:, child_offset : child_offset + parent_width]
        syn = _bits_to_index(parent_syndrome)
        # Each child supplies child.k consecutive logical bits to the parent.
        # Sum over all parent stabilizers before selecting a logical class.
        local_ops = data["local_ops"]
        scores = np.zeros((len(syn), *local_ops.shape[1:3]), dtype=np.float64)
        batch = np.arange(len(syndrome))
        logical_offset = 0
        child_classes = []
        for child, prob in zip(code.children, child_probs):
            bits = local_ops[..., logical_offset : logical_offset + child.k]
            classes = _bits_to_index(bits)
            child_classes.append(classes)
            scores += prob[batch[:, None, None], classes[syn]]
            logical_offset += child.k
        log_prob = scipy.special.logsumexp(scores, axis=2)
        log_prob -= scipy.special.logsumexp(log_prob, axis=1, keepdims=True)

        # Recover one representative per logical class using its best branch.
        best = scores.argmax(axis=2)
        logical = np.arange(best.shape[1])
        blocks = []
        for classes, options in zip(child_classes, child_recoveries):
            desired = classes[syn[:, None], logical, best]
            blocks.append(options[batch[:, None], desired])
        recovery_options = np.concatenate(blocks, axis=2)
        return log_prob, recovery_options

    def _syndrome_width(self, code: CSSCode) -> int:
        side = code.stabilizers[:, code.n:] if self.XZ == "X" else code.stabilizers[:, :code.n]
        return int(np.count_nonzero(np.any(side, axis=1)))

    def _side_matrices_for_code(self, code: CSSCode) -> tuple[np.ndarray, np.ndarray]:
        n = code.n
        if self.XZ == "X":
            check = code.stabilizers[:, n:]
            logical = code.logical_x[:, :n]
        else:
            check = code.stabilizers[:, :n]
            logical = code.logical_z[:, n:]
        check = check[np.any(check, axis=1)]
        return check.astype(np.uint8), logical.astype(np.uint8)

    def _local_table(self, code: CSSCode) -> dict[str, np.ndarray]:
        key = id(code)
        if key in self._table_cache:
            return self._table_cache[key]
        check, logical = self._side_matrices_for_code(code)
        # Z checks detect X errors and vice versa. Equivalent recoveries
        # differ by stabilizers of the same type as the error.
        x_side, z_side = slice(None, code.n), slice(code.n, None)
        error, detector = (x_side, z_side) if self.XZ == "X" else (z_side, x_side)
        mask = np.any(code.stabilizers[:, detector], axis=1)
        pure_generators = code.pure_errors[mask, error]
        stabilizers = code.stabilizers[~mask, error]

        pure = (_index_to_bits(np.arange(2**len(check)), len(check)) @ pure_generators) % 2
        stab_bits = _index_to_bits(np.arange(2**len(stabilizers)), len(stabilizers))
        stabilizer_list = (stab_bits @ stabilizers) % 2
        logical_list = (_index_to_bits(np.arange(2**code.k), code.k) @ logical) % 2
        # local_ops[syndrome, logical_class, stabilizer_choice, qubit]
        local_ops = (pure[:, None, None, :] ^ logical_list[None, :, None, :] ^ stabilizer_list[None, None, :, :]).astype(np.uint8)
        weight = local_ops.sum(axis=3)
        score = np.log(self.p) * weight + np.log1p(-self.p) * (local_ops.shape[3] - weight)
        prob = scipy.special.logsumexp(score, axis=2)
        # prob[syndrome, logical_class] = log probability of logical class given syndrome
        prob -= scipy.special.logsumexp(prob, axis=1, keepdims=True)
        # best_stabilizer[syndrome, logical_class] = index of stabilizer choice that maximizes score
        best_stabilizer = np.argmax(score, axis=2)
        # recovery[syndrome, logical_class], the best recovery for each syndrome and logical class
        recovery = local_ops[np.arange(local_ops.shape[0])[:, None], np.arange(local_ops.shape[1])[None, :], best_stabilizer]
        data = {
            "check": check,
            "local_ops": local_ops,
            "prob": prob,
            "recovery": recovery.astype(np.uint8),
        }
        self._table_cache[key] = data
        return data


class CombinedPoulinDecoder:
    """syndrome: (X-error syndrome, Z-error syndrome)"""
    _LIKELIHOOD_TIE_ATOL = 1e-12

    def __init__(
        self,
        code: StabilizerCode,
        px: float,
        py: float,
        pz: float,
    ):
        self.code = code
        self._table_cache = {}
        self.set_error_model(px, py, pz)

    def set_error_model(self, px: float, py: float, pz: float) -> None:
        assert px >= 0 and py >= 0 and pz >= 0 and px + py + pz <= 1
        self.px = px
        self.py = py
        self.pz = pz
        probabilities = np.array([1 - px - py - pz, px, pz, py], dtype=np.float64)
        with np.errstate(divide="ignore"):
            self._log_probabilities = np.log(probabilities)
        self._table_cache = {}

    def decode(self, syndrome: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        return self.decode_syndrome(syndrome)

    @classmethod
    def _best_logical_class(cls, log_prob: np.ndarray) -> np.ndarray:
        maximum = np.max(log_prob, axis=1, keepdims=True)
        tied = log_prob >= maximum - cls._LIKELIHOOD_TIE_ATOL
        return np.argmax(tied, axis=1)

    def decode_syndrome(self, syndrome: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        s = np.asarray(syndrome, dtype=np.uint8)
        assert s.ndim == 2 and s.shape[1] == self.code.n - self.code.k
        log_prob, recovery_options = self._decode_syndrome_node(s, self.code)
        best_logical = self._best_logical_class(log_prob)
        recovery = recovery_options[np.arange(s.shape[0]), best_logical].astype(np.uint8)
        return recovery, {-1: log_prob}

    def decode_syndrome_with_logical(
        self,
        syndrome: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
        recovery, probabilities = self.decode_syndrome(syndrome)
        best_logical = self._best_logical_class(probabilities[-1])
        return recovery, best_logical, probabilities

    def _decode_syndrome_node(
        self,
        syndrome: np.ndarray,
        code: StabilizerCode,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not code.children:
            data = self._local_table(code)
            syn = _bits_to_index(syndrome)
            return data["prob"][syn], data["recovery"][syn]

        data = self._local_table(code.parent)
        child_probs = []
        child_recoveries = []
        child_offset = 0
        for child in code.children:
            child_width = child.n - child.k
            prob, recovery = self._decode_syndrome_node(syndrome[:, child_offset : child_offset + child_width], child)
            child_probs.append(prob)
            child_recoveries.append(recovery)
            child_offset += child_width
        parent_width = code.parent.n - code.parent.k
        syn = _bits_to_index(syndrome[:, child_offset : child_offset + parent_width])
        local_ops = data["local_ops"][syn]
        x3 = np.zeros(local_ops.shape[:3], dtype=np.float64)
        batch = np.arange(syndrome.shape[0])[:, None, None]
        logical_offsets = np.cumsum([0] + [child.k for child in code.children])
        for child_i, child in enumerate(code.children):
            start = logical_offsets[child_i]
            stop = logical_offsets[child_i + 1]
            child_bits = np.concatenate([local_ops[..., start:stop], local_ops[..., code.parent.n + start : code.parent.n + stop]], axis=-1)
            child_logical = _bits_to_index(child_bits)
            x3 += child_probs[child_i][batch, child_logical]
        log_prob = scipy.special.logsumexp(x3, axis=2)
        normalizer = scipy.special.logsumexp(log_prob, axis=1)
        finite = np.isfinite(normalizer)
        log_prob[finite] -= normalizer[finite, None]

        best_stabilizer = np.argmax(x3, axis=2)
        recovery_options = np.zeros((syndrome.shape[0], data["logical_list"].shape[0], 2 * code.n), dtype=np.uint8)
        physical_offset = np.cumsum([0] + [child.n for child in code.children])
        batch_flat = np.arange(syndrome.shape[0])
        for parent_logical in range(data["logical_list"].shape[0]):
            for child_i, child in enumerate(code.children):
                start = logical_offsets[child_i]
                stop = logical_offsets[child_i + 1]
                selected = local_ops[batch_flat, parent_logical, best_stabilizer[:, parent_logical]]
                desired = _bits_to_index(
                    np.concatenate(
                        [selected[:, start:stop], selected[:, code.parent.n + start : code.parent.n + stop]],
                        axis=1,
                    )
                )
                child_recovery = child_recoveries[child_i][batch_flat, desired]
                start_q = physical_offset[child_i]
                stop_q = physical_offset[child_i + 1]
                recovery_options[:, parent_logical, start_q:stop_q] = child_recovery[:, : child.n]
                recovery_options[:, parent_logical, code.n + start_q : code.n + stop_q] = child_recovery[:, child.n :]
        return log_prob, recovery_options

    def _local_table(self, code: StabilizerCode) -> dict[str, np.ndarray]:
        key = id(code)
        if key in self._table_cache:
            return self._table_cache[key]
        syndrome_bits = np.array(list(itertools.product([0, 1], repeat=code.n - code.k)), dtype=np.uint8)
        logical_bits = np.array(list(itertools.product([0, 1], repeat=2*code.k)), dtype=np.uint8)
        stabilizer_list = (syndrome_bits @ code.stabilizers) % 2
        pure_list = (syndrome_bits @ code.pure_errors) % 2
        logical_generators = np.concatenate([code.logical_x, code.logical_z], axis=0)
        logical_list = (logical_bits @ logical_generators) % 2
        local_ops = (pure_list[:, None, None, :] ^ logical_list[None, :, None, :] ^ stabilizer_list[None, None, :, :]).astype(np.uint8)
        pauli = local_ops[..., :code.n] + 2*local_ops[..., code.n:]
        score = self._log_probabilities[pauli].sum(axis=3)
        prob = scipy.special.logsumexp(score, axis=2)
        normalizer = scipy.special.logsumexp(prob, axis=1)
        finite = np.isfinite(normalizer)
        prob[finite] -= normalizer[finite, None]
        best_stabilizer = np.argmax(score, axis=2)
        recovery = local_ops[ np.arange(local_ops.shape[0])[:, None], np.arange(local_ops.shape[1])[None, :], best_stabilizer]
        data = {
            "pure_list": pure_list,
            "stabilizer_list": stabilizer_list,
            "logical_list": logical_list,
            "local_ops": local_ops,
            "prob": prob,
            "recovery": recovery.astype(np.uint8),
        }
        self._table_cache[key] = data
        return data


class ECTHistoryDecoder:
    """Recover the post-teleportation frame F' using s_M, s_F', and logical_m.

    ``logical_m`` is the first decoder's selected logical-class index in
    R(s_M), not the unknown true logical class of the measurement frame M.
    The internal channel retains the correlation between M and D = M xor F,
    where F is the output frame before teleportation correction.

    Callers supply a valid code and a normalized, finite, strictly positive
    (4, 4) ``joint_md`` array, ordered [I, X, Z, Y] on both axes. Inputs are
    trusted throughout this class; invalid-input behavior is unspecified.
    """

    _MAX_CONTRACTION_CELLS = 1_000_000

    def __init__(
        self,
        code: StabilizerCode,
        joint_md: np.ndarray,
    ):
        self.code = code
        self._leaf_table_cache: dict[int, np.ndarray] = {}
        self._local_decomposition_cache: dict[int, dict[str, np.ndarray]] = {}
        self._child_logical_cache: dict[int, np.ndarray] = {}
        self.set_joint_error_model(joint_md)

    @classmethod
    def from_ect_rates(
        cls,
        code: StabilizerCode,
        p_a: float,
        p_b: float,
        p_c: float,
    ) -> "ECTHistoryDecoder":
        """Construct the ECT channel from trusted depolarizing rates.

        Supply finite rates in [0, 1] that produce a strictly positive kernel.
        """
        rates = np.asarray([p_a, p_b, p_c], dtype=np.float64)
        pauli_probabilities = [
            np.array([1 - p, p / 3, p / 3, p / 3], dtype=np.float64)
            for p in rates
        ]
        joint_md = np.zeros((4, 4), dtype=np.float64)
        for error_a, error_b, error_c in itertools.product(range(4), repeat=3):
            ax, az = error_a & 1, error_a >> 1
            bx, bz = error_b & 1, error_b >> 1
            cx, cz = error_c & 1, error_c >> 1
            measurement = (ax ^ bx) + 2 * (az ^ bz ^ cz)
            difference = (ax ^ cx) + 2 * (az ^ bz)
            probability = (
                pauli_probabilities[0][error_a]
                * pauli_probabilities[1][error_b]
                * pauli_probabilities[2][error_c]
            )
            joint_md[measurement, difference] += probability
        return cls(code, joint_md)

    def set_joint_error_model(self, joint_md: np.ndarray) -> None:
        """Copy a trusted positive, normalized (4, 4) channel; clear leaf tables."""
        self.joint_md = np.array(joint_md, dtype=np.float64, copy=True)
        self._leaf_table_cache = {}

    def decode(
        self,
        syndrome_m: np.ndarray,
        syndrome_f: np.ndarray,
        logical_m: int | np.ndarray,
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """Alias for decode_syndrome; syndrome_f is the syndrome of F'."""
        return self.decode_syndrome(syndrome_m, syndrome_f, logical_m)

    def decode_syndrome(
        self,
        syndrome_m: np.ndarray,
        syndrome_f: np.ndarray,
        logical_m: int | np.ndarray,
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """Return a physical recovery for F' and its logical log posterior.

        Supply binary ``syndrome_m`` and ``syndrome_f`` arrays of shape
        (batch, code.n - code.k), representing s_M and s_F' respectively.
        ``logical_m`` is an integer scalar or (batch,) array in [0, 4**k),
        giving the logical-class index of the first recovery R(s_M).

        The uint8 recovery has shape (batch, 2*code.n) and equals
        E(s_F') xor the predicted logical operator. The dictionary entry -1
        contains normalized natural-log probabilities of shape (batch, 4**k).
        Exactly tied final classes select the first index. No input validity
        checks are performed.
        """
        sm = np.asarray(syndrome_m, dtype=np.uint8)
        sf = np.asarray(syndrome_f, dtype=np.uint8)
        logical_indices = np.broadcast_to(
            np.asarray(logical_m, dtype=np.int64), (sm.shape[0],)
        )
        logical_count = 4**self.code.k

        sd = sm ^ sf
        joint_log_prob = self._decode_joint_node(sm, sd, self.code)
        log_prob_d = scipy.special.logsumexp(joint_log_prob, axis=1)
        log_prob_d -= scipy.special.logsumexp(log_prob_d, axis=1)[:, None]

        batch = np.arange(sm.shape[0])
        logical_f = np.arange(logical_count, dtype=np.int64)
        logical_d = logical_indices[:, None] ^ logical_f[None, :]
        conditional_f = log_prob_d[batch[:, None], logical_d].copy()
        best_logical_f = np.argmax(conditional_f, axis=1)

        # Construct E(s_F') xor the predicted final logical operator directly.
        logical_generators = np.concatenate(
            [self.code.logical_x, self.code.logical_z], axis=0
        )
        logical_bits = _index_to_bits(best_logical_f, 2 * self.code.k)
        recovery = (
            ((sf @ self.code.pure_errors) % 2)
            ^ ((logical_bits @ logical_generators) % 2)
        ).astype(np.uint8)
        return recovery, {-1: conditional_f}

    def _decode_joint_node(
        self,
        syndrome_m: np.ndarray,
        syndrome_d: np.ndarray,
        code: StabilizerCode,
    ) -> np.ndarray:
        if not code.children:
            table = self._leaf_joint_table(code)
            return table[
                _bits_to_index(syndrome_m),
                _bits_to_index(syndrome_d)]

        child_probabilities = []
        child_offset = 0
        for child in code.children:
            child_width = child.n - child.k
            child_probabilities.append(
                self._decode_joint_node(
                    syndrome_m[:, child_offset : child_offset + child_width],
                    syndrome_d[:, child_offset : child_offset + child_width],
                    child,
                )
            )
            child_offset += child_width

        parent = code.parent
        parent_width = parent.n - parent.k
        parent_sm = syndrome_m[:, child_offset : child_offset + parent_width]
        parent_sd = syndrome_d[:, child_offset : child_offset + parent_width]
        child_logical = self._child_logical_mappings(code)
        local_m = child_logical[_bits_to_index(parent_sm)]
        local_d = child_logical[_bits_to_index(parent_sd)]

        batch_size = syndrome_m.shape[0]
        logical_count = 4**parent.k
        stabilizer_count = 2 ** (parent.n - parent.k)
        candidate_cells = (
            logical_count
            * logical_count
            * stabilizer_count
            * stabilizer_count
        )
        chunk_size = max(1, self._MAX_CONTRACTION_CELLS // candidate_cells)
        result = np.full(
            (batch_size, logical_count, logical_count),
            -np.inf,
            dtype=np.float64,
        )
        for batch_start in range(0, batch_size, chunk_size):
            batch_stop = min(batch_start + chunk_size, batch_size)
            chunk_length = batch_stop - batch_start
            score = np.zeros(
                (chunk_length,
                logical_count,
                logical_count,
                stabilizer_count,
                stabilizer_count,
                ), dtype=np.float64)
            batch_index = np.arange(chunk_length)[:, None, None, None, None]
            for child_i, child in enumerate(code.children):
                child_m = local_m[batch_start:batch_stop, child_i]
                child_d = local_d[batch_start:batch_stop, child_i]
                child_log_prob = child_probabilities[child_i][batch_start:batch_stop]
                score += child_log_prob[
                    batch_index,
                    child_m[:, :, None, :, None],
                    child_d[:, None, :, None, :]]

            chunk_result = self._logsumexp_stabilizers(score)
            normalizer = scipy.special.logsumexp(
                chunk_result,
                axis=(1, 2))
            finite = np.isfinite(normalizer)
            chunk_result[finite] -= normalizer[finite, None, None]
            result[batch_start:batch_stop] = chunk_result
        return result

    def _leaf_joint_table(self, code: StabilizerCode) -> np.ndarray:
        key = id(code)
        if key in self._leaf_table_cache:
            return self._leaf_table_cache[key]

        syndrome_count = 2 ** (code.n - code.k)
        logical_count = 4**code.k
        syndrome_bits = code.n - code.k
        logical_bits = 2 * code.k
        state_count = 1 << (2 * (syndrome_bits + logical_bits))
        state_index = np.arange(state_count, dtype=np.int64)
        probability = np.zeros(state_count, dtype=np.float64)
        probability[0] = 1
        local_labels = self._single_pauli_labels(code)

        for qubit in range(code.n): # Enumerate each qubit
            updated = np.zeros_like(probability)
            for pauli_m, pauli_d in itertools.product(range(4), repeat=2): # Enumerate each joint Pauli operator
                local_probability = self.joint_md[pauli_m, pauli_d]
                if local_probability == 0: # Ignore impossible errors
                    continue
                sm, lm = local_labels[qubit, pauli_m]
                sd, ld = local_labels[qubit, pauli_d]
                shift = (
                    sm
                    | (lm << syndrome_bits)
                    | (sd << (syndrome_bits + logical_bits))
                    | (ld << (2 * syndrome_bits + logical_bits)))
                updated += local_probability * probability[state_index ^ shift]
            probability = updated

        joint_probability = probability.reshape(
            logical_count,
            syndrome_count,
            logical_count,
            syndrome_count).transpose(3, 1, 2, 0)
        with np.errstate(divide="ignore"):
            log_probability = np.log(joint_probability)
        normalizer = scipy.special.logsumexp(log_probability, axis=(2, 3))
        finite = np.isfinite(normalizer)
        log_probability[finite] -= normalizer[finite, None, None]
        self._leaf_table_cache[key] = log_probability
        return log_probability

    def _single_pauli_labels(self, code: StabilizerCode) -> np.ndarray:
        errors = np.zeros((4 * code.n, 2 * code.n), dtype=np.uint8)
        for qubit in range(code.n):
            for pauli in range(4):
                row = 4 * qubit + pauli
                errors[row, qubit] = pauli & 1
                errors[row, code.n + qubit] = pauli >> 1

        check = np.concatenate([code.stabilizers[:, code.n :], code.stabilizers[:, : code.n]], axis=1)
        syndrome = (errors @ check.T) % 2
        delta = errors ^ ((syndrome @ code.pure_errors) % 2)
        logical_x = (
            delta[:, : code.n] @ code.logical_z[:, code.n :].T
            + delta[:, code.n :] @ code.logical_z[:, : code.n].T
        ) % 2
        logical_z = (
            delta[:, : code.n] @ code.logical_x[:, code.n :].T
            + delta[:, code.n :] @ code.logical_x[:, : code.n].T
        ) % 2
        logical = _bits_to_index(np.concatenate([logical_x, logical_z], axis=1))
        return np.stack([_bits_to_index(syndrome), logical], axis=1).reshape(
            code.n,
            4,
            2,
        )

    def _local_decomposition(self, code: StabilizerCode) -> dict[str, np.ndarray]:
        key = id(code)
        if key in self._local_decomposition_cache:
            return self._local_decomposition_cache[key]
        syndrome_bits = np.array(list(itertools.product([0, 1], repeat=code.n - code.k)), dtype=np.uint8)
        logical_bits = np.array(list(itertools.product([0, 1], repeat=2 * code.k)), dtype=np.uint8)
        stabilizer_list = (syndrome_bits @ code.stabilizers) % 2
        pure_list = (syndrome_bits @ code.pure_errors) % 2
        logical_generators = np.concatenate([code.logical_x, code.logical_z], axis=0)
        logical_list = (logical_bits @ logical_generators) % 2
        local_ops = (pure_list[:, None, None, :] ^ logical_list[None, :, None, :] ^ stabilizer_list[None, None, :, :]).astype(np.uint8)
        data = {"local_ops": local_ops}
        self._local_decomposition_cache[key] = data
        return data

    def _child_logical_mappings(self, code: StabilizerCode) -> np.ndarray:
        key = id(code)
        if key in self._child_logical_cache:
            return self._child_logical_cache[key]

        parent = code.parent
        local_ops = self._local_decomposition(parent)["local_ops"]
        logical_offsets = np.cumsum([0] + [child.k for child in code.children])
        child_logical = []
        for child_i, child in enumerate(code.children):
            start = logical_offsets[child_i]
            stop = logical_offsets[child_i + 1]
            child_bits = np.concatenate(
                [local_ops[..., start:stop],
                local_ops[..., parent.n + start : parent.n + stop]],
                axis=-1)
            child_logical.append(_bits_to_index(child_bits))
        mappings = np.stack(child_logical, axis=1)
        self._child_logical_cache[key] = mappings
        return mappings

    @staticmethod
    def _logsumexp_stabilizers(score: np.ndarray) -> np.ndarray:
        maximum = np.max(score, axis=(3, 4))
        finite = np.isfinite(maximum)
        offset = np.where(finite, maximum, 0.0)
        score -= offset[..., None, None]
        np.exp(score, out=score)
        result = score.sum(axis=(3, 4))
        with np.errstate(divide="ignore", invalid="ignore"):
            np.log(result, out=result)
        result += offset
        result[np.isneginf(maximum)] = -np.inf
        result[np.isposinf(maximum)] = np.inf
        result[np.isnan(maximum)] = np.nan
        return result


class _VerificationTableau(TableauSim):
    def _collapse_random_measurement(self, row: int) -> None:
        raise ValueError("Verification requires deterministic ideal flag measurements")


class JointPoulinDecoder:
    """Exact block maximum likelihood for a dorsim stabilizer code.

    Rows of joint_prob are P(E | flags), with shape (2**m, 4**n).
    All indices use big-endian bits, including physical and logical (x | z)
    vectors (one qubit gives I, Z, X, Y). A zero row denotes impossible flags.
    Enumeration is exponential in the total block size, even for concatenation.
    """

    def __init__(self, code: StabilizerCode, joint_prob: np.ndarray):
        self.code = code
        self.set_joint_error_model(joint_prob)

    @staticmethod
    def _normalize(prob: np.ndarray) -> np.ndarray:
        mass = prob.sum(axis=-1, keepdims=True)
        return np.divide(prob, mass, out=prob, where=mass > 0)

    @classmethod
    def get_joint_prob_from_circuit(
        cls, circuit: Circuit, p: float, *, return_flag_prob: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Enumerate P(E_out | f) and optionally return P(f) as a second array.

        Unmeasured qubits in ascending order are data. Each flag is measured
        once, in record order. The ideal reference starts in |0...0>, with H
        preparing plus states. Flags are flips relative to this reference.
        Only initial flag resets and noiseless verification are supported.
        Independent DEPOLARIZE1(p) gives (1-p, p/3, p/3, p/3) per data qubit.
        """
        if not 0 <= p <= 1:
            raise ValueError("p must be in [0, 1]")
        total = circuit.num_qubits
        clean = circuit.without_noise()
        if any(op.p for op in circuit.operations):
            raise ValueError("Supply noise through p only")
        flags = set()
        touched = set()
        verification = Circuit(total)
        for op in clean.operations:
            if op.name not in CLIFFORD_GATES | {"M", "MX", "R"}:
                raise ValueError(f"Unsupported verification gate {op.name}")
            qubits = {q for q in op.targets if isinstance(q, int)}
            if not qubits.issubset(range(total)) or qubits & flags:
                raise ValueError("Invalid qubit or reuse of a measured flag")
            if op.name == "R":
                if qubits & touched:
                    raise ValueError("Only initial flag resets are supported")
                # A fresh flag already has zero error. PauliFrame.run would
                # inject a random stabilizer on reset, changing E_out.
                continue
            if op.name in {"M", "MX"}:
                flags.update(qubits)
            touched.update(qubits)
            verification.operations.append(op)
        if len(flags) != circuit.num_measurements or any(
            op.name == "R" and not flags.issuperset(op.targets) for op in clean.operations
        ):
            raise ValueError("Only flags can be initialized and measured, once per flag")
        _VerificationTableau(verification).run()

        data = sorted(set(range(total)) - flags)
        n = len(data)
        columns = data + [total + q for q in data]
        errors = _index_to_bits(np.arange(4**n), 2*n)
        weight = (errors[:, :n] | errors[:, n:]).sum(axis=1)
        prior = (1 - p)**(n - weight) * (p / 3)**weight
        frame = PauliFrame(verification, len(errors))
        frame.frame.fill(0)
        frame.frame[:, columns] = errors
        frame.run()
        labels = _bits_to_index(frame.measurement_flips) * 4**n + _bits_to_index(frame.frame[:, columns])
        rows = 2**len(flags)
        joint = np.bincount(labels, weights=prior, minlength=rows * 4**n).reshape(rows, -1)
        flag_prob = joint.sum(axis=1)
        conditional = cls._normalize(joint)
        return (conditional, flag_prob) if return_flag_prob else conditional

    @staticmethod
    def _fwht(prob: np.ndarray) -> np.ndarray:
        """Unnormalized Walsh transform on the last axis, W(W(x)) = N x."""
        out = np.array(prob, dtype=np.float64, order="C", copy=True)
        n = out.shape[-1]
        if not n or n & (n - 1):
            raise ValueError("FWHT length must be a power of two")
        step = 1
        while step < n:
            pairs = out.reshape(-1, 2, step)
            left, right = pairs[:, 0], pairs[:, 1]
            original = left.copy()
            left += right
            np.subtract(original, right, out=right)
            step *= 2
        return out

    @staticmethod
    @lru_cache(maxsize=16)
    def _transform_indices(width: int, matrix_bytes: bytes) -> np.ndarray:
        """Build the image of every index by XORing packed matrix columns."""
        matrix = np.frombuffer(matrix_bytes, dtype=np.uint8).reshape(width, width)
        indices = np.zeros(1 << width, dtype=np.int64)
        for i, column in enumerate(_bits_to_index(matrix.T)[::-1]):
            size = 1 << i
            indices[size:2*size] = indices[:size] ^ column
        return indices

    @classmethod
    def _transform_prob(cls, prob: np.ndarray, transformation: np.ndarray | None) -> np.ndarray:
        """Push P through e -> T e over GF(2), summing colliding preimages."""
        if transformation is None:
            return prob
        matrix = np.asarray(transformation)
        width = prob.shape[1].bit_length() - 1
        if matrix.shape != (width, width) or not np.all((matrix == 0) | (matrix == 1)):
            raise ValueError("Expected a binary (2*n, 2*n) transformation")
        indices = cls._transform_indices(width, matrix.astype(np.uint8).tobytes())
        return np.stack([np.bincount(indices, weights=row, minlength=len(indices)) for row in prob])

    @classmethod
    def get_joint_prob(
        cls, P_a: np.ndarray, P_b: np.ndarray, T_a: np.ndarray | None = None,
        T_b: np.ndarray | None = None, *, independent: bool = True,
    ) -> np.ndarray:
        """Compute P(T_a a XOR T_b b | f_a, f_b) by XOR convolution.

        Matrices act on column vectors and default to identity. Rows concatenate
        A's flag bits before B's. Calling this asserts separate flag records and
        independent sources. Marginals alone cannot specify a dependent model.
        """
        if not independent:
            raise ValueError("Shared flags or dependent blocks require a joint source model")
        a, b = P_a, P_b
        if a.shape[1] != b.shape[1]:
            raise ValueError("Blocks must have equal qubit counts")
        wa = cls._fwht(cls._transform_prob(a, T_a))
        wb = cls._fwht(cls._transform_prob(b, T_b))
        result = cls._fwht(wa[:, None, :] * wb[None, :, :]).reshape(-1, a.shape[1])
        result /= a.shape[1]
        np.maximum(result, 0, out=result)
        return cls._normalize(result)

    @classmethod
    def get_ect_prob(cls, P_a: np.ndarray, P_b: np.ndarray, P_c: np.ndarray) -> np.ndarray:
        """Combine independent blocks before H(B), CX(B,C), CX(A,B).\\
        For MX(A) and M(B), the measurement flips are m_X = z_A + x_B + z_C
        and m_Z = x_A + z_B over GF(2). Return (m_Z | m_X) for dorsim's
        (x | z) checks, with flags concatenated in A, B, C order.
        """
        width = P_a.shape[1].bit_length() - 1
        n = width // 2
        swap = np.roll(np.eye(width, dtype=np.uint8), n, axis=0)
        z_only = np.zeros_like(swap)
        z_only[n:, n:] = np.eye(n, dtype=np.uint8)
        ab = cls.get_joint_prob(P_a, P_b, T_b=swap)
        return cls.get_joint_prob(ab, P_c, T_b=z_only)

    @classmethod
    def get_out_prob(cls, P_b: np.ndarray, P_c: np.ndarray) -> np.ndarray:
        """Combine independent blocks before H(B), CX(B,C).
        x_out = z_B + x_C
        z_out = z_C
        """
        width = P_b.shape[1].bit_length() - 1
        n = width // 2
        z_only = np.zeros((width, width), dtype=np.uint8)
        z_only[:n, n:] = np.eye(n, dtype=np.uint8)
        return cls.get_joint_prob(P_b, P_c, T_a=z_only)

    def set_joint_error_model(self, joint_prob: np.ndarray) -> None:
        """Sum P(E | f) over stabilizer cosets and cache P(logical | f, s)."""
        prob = joint_prob
        code = self.code
        if prob.shape[1] != 4**code.n:
            raise ValueError("Distribution width must equal 4**code.n")
        self.num_flags = prob.shape[0].bit_length() - 1
        # Pure errors commute with the logical generators. Thus pairing E
        # with (logical Z, logical X) directly yields its logical (x | z).
        operators = np.vstack((code.stabilizers, code.logical_z, code.logical_x))
        check = np.roll(operators, code.n, axis=1)
        errors = _index_to_bits(np.arange(prob.shape[1]), 2*code.n)
        labels = _bits_to_index((errors @ check.T) % 2)
        cells = 2**(code.n + code.k)
        table = np.stack([np.bincount(labels, weights=row, minlength=cells) for row in prob])
        table = table.reshape(len(prob), 2**(code.n - code.k), 4**code.k)
        self.joint_logical_prob = self._normalize(table)
        self.lookup_table = self.joint_logical_prob.argmax(axis=-1)
        logical_bits = _index_to_bits(np.arange(4**code.k), 2*code.k)
        self._logical_ops = (logical_bits @ np.vstack((code.logical_x, code.logical_z))) % 2
        self._pure_errors = code.pure_errors

    def _indices(self, syndrome, flags):
        s = np.asarray(syndrome)
        if s.ndim != 2 or s.shape[1] != self.code.n - self.code.k or not np.all((s == 0) | (s == 1)):
            raise ValueError("Expected binary syndromes of shape (shots, n-k)")
        if flags is None and not self.num_flags:
            f = 0
        else:
            bits = np.asarray(flags)
            if bits.shape != (len(s), self.num_flags) or not np.all((bits == 0) | (bits == 1)):
                raise ValueError("Expected binary flags of shape (shots, num_flags)")
            f = _bits_to_index(bits)
        return f, _bits_to_index(s)

    def decode_soft(self, syndrome: np.ndarray, flags: np.ndarray | None = None) -> np.ndarray:
        """Return P(logical | f, s) per shot, with zeros for impossible records."""
        return self.joint_logical_prob[self._indices(syndrome, flags)]

    def decode_syndrome(
        self, syndrome: np.ndarray, flags: np.ndarray | None = None
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """Return T(s) XOR L_ML and {-1: log P(logical | f, s)} for a batch."""
        indices = self._indices(syndrome, flags)
        logical = self.lookup_table[indices]
        pure = (np.asarray(syndrome, dtype=np.uint8) @ self._pure_errors) % 2
        recovery = (pure ^ self._logical_ops[logical]).astype(np.uint8)
        with np.errstate(divide="ignore"):
            return recovery, {-1: np.log(self.joint_logical_prob[indices])}

    decode = decode_syndrome
