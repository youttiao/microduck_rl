"""Head orientation -> duck joint angles, solved against the real MJCF.

Why an IK instead of a formula
-------------------------------
The duck's head is four hinges: `neck_pitch`, `head_pitch`, `head_yaw`,
`head_roll`. Their axes are all "0 0 1" in their own bodies' local frames,
and the `neck_pitch` body is mounted 180 degrees off, so the joints do NOT
compose into a simple Euler chain: `neck_pitch > 0` tips the head BACK while
`head_pitch > 0` nods the chin DOWN. Hand-writing the composition gets the
signs wrong in a way that is easy to miss and hard to debug.

So: build the real model and solve numerically. The head's "look" frame is
the `head_camera` site (x = forward, y = left, z = up) -- the frame the robot
actually has. At HOME it coincides with the trunk frame.

Solver
------
Damped least squares on the orientation error. For a site rigidly attached to
a body, the site's angular velocity is the body's, and for hinge joints the
body's angular velocity is the sum of axis_i * dq_i, so the angular Jacobian
is just the joint axes in world coordinates.

The model is loaded once; each solve is a handful of forward passes, which is
milliseconds -- fast enough to retarget a whole motion offline.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# The four head joints, in the order the solver works with them.
HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")

# The duck's standing pose (microduck_constants.HOME_FRAME). The legs matter
# for the trunk's absolute attitude, so they are needed to know where the
# trunk actually sits at rest.
HOME_HEAD = {"neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0}

HOME_LEGS = {
    "left_hip_yaw": 0.0, "left_hip_roll": -0.0873, "left_hip_pitch": -0.4579,
    "left_knee": -0.0049, "left_ankle": 0.4530,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0873, "right_hip_pitch": 0.4579,
    "right_knee": 0.0049, "right_ankle": -0.4530,
}


class DuckHeadIK:
    """Solve the four head joints for a desired head orientation.

    Parameters
    ----------
    xml : path to the duck's MJCF (the ground-contact model, which is what
        the expressive env uses).
    look_site : the site whose frame defines "the head is looking this way".
    """

    def __init__(self, xml: str | Path, look_site: str = "head_camera",
                 home: dict[str, float] | None = None):
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.look_site = look_site

        self.jid = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in HEAD_JOINTS
        }
        if any(j < 0 for j in self.jid.values()):
            missing = [n for n, j in self.jid.items() if j < 0]
            raise ValueError(f"model has no {missing} joint(s)")

        # qpos is addressed by jnt_qposadr, NOT by joint id: the free joint at
        # the root occupies qpos[0:7], so joint id 7 is qpos[13]. Writing
        # qpos[jid] corrupts the root quaternion instead of a joint.
        self.qadr = {
            name: int(self.model.jnt_qposadr[self.jid[name]])
            for name in HEAD_JOINTS
        }

        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, look_site)
        if sid < 0:
            raise ValueError(f"model has no site {look_site!r}")
        self.sid = sid

        # Joint limits straight from the model, so the solver never proposes
        # something the hardware cannot do.
        self.lo = np.array([self.model.jnt_range[self.jid[n], 0] for n in HEAD_JOINTS])
        self.hi = np.array([self.model.jnt_range[self.jid[n], 1] for n in HEAD_JOINTS])
        # The same limits keyed by the expressive env's channel names, so a
        # caller can check "is this reference inside the joint's range?".
        self.lo_names = list(HEAD_JOINTS)

        # The body each joint rotates, so we can get its world axis.
        self.jnt_body = np.array([self.model.jnt_bodyid[self.jid[n]] for n in HEAD_JOINTS])

        home = home or HOME_HEAD
        self.q_home = np.array([home[n] for n in HEAD_JOINTS])
        self._set(self.q_home)
        mujoco.mj_forward(self.model, self.data)
        # The head's frame at HOME: the neutral pose the human's neutral head
        # is mapped onto.
        self.R_home = self._site_R().copy()

        # The duck at its full standing pose: where the trunk actually sits
        # and where the head looks, relative to the trunk. The env measures
        # the trunk's ABSOLUTE roll and pitch, so a retargeted reference has
        # to start from these numbers, not from zero.
        self.trunk_rpy_home = self._trunk_rpy_at_home()
        self.R_rel_home = self._head_rel_to_trunk_at_home()

    # -- internals ---------------------------------------------------------

    def _set(self, q: np.ndarray) -> None:
        for name, v in zip(HEAD_JOINTS, q):
            self.data.qpos[self.qadr[name]] = v

    def _set_full_home(self) -> None:
        """Put the whole robot in its standing pose (legs included)."""
        for name, v in {**HOME_LEGS, **HOME_HEAD}.items():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                self.data.qpos[int(self.model.jnt_qposadr[jid])] = v
        # The free joint's quaternion: identity, i.e. the trunk upright.
        root = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        if root >= 0:
            adr = int(self.model.jnt_qposadr[root])
            self.data.qpos[adr + 3] = 1.0

    def _trunk_rpy_at_home(self) -> np.ndarray:
        """(roll, pitch, yaw) of the trunk at the full standing pose."""
        self._set_full_home()
        mujoco.mj_forward(self.model, self.data)
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        R = self.data.xmat[bid].reshape(3, 3)
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        pitch = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        return np.array([roll, pitch, yaw])

    def _head_rel_to_trunk_at_home(self) -> np.ndarray:
        """The head's frame relative to the trunk, at the standing pose."""
        self._set_full_home()
        mujoco.mj_forward(self.model, self.data)
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        R_t = self.data.xmat[bid].reshape(3, 3)
        return R_t.T @ self._site_R()

    def _site_R(self) -> np.ndarray:
        return self.data.site_xmat[self.sid].reshape(3, 3).copy()

    def _axes_world(self) -> np.ndarray:
        """(3, 4) world axes of the four head joints."""
        out = np.zeros((3, len(HEAD_JOINTS)))
        for k, b in enumerate(self.jnt_body):
            R = self.data.xmat[b].reshape(3, 3)
            a = self.model.jnt_axis[self.jid[HEAD_JOINTS[k]]]
            out[:, k] = R @ a
        return out

    # -- public ------------------------------------------------------------

    def head_orientation(self, q: np.ndarray) -> np.ndarray:
        """World rotation of the look frame for joint values `q`."""
        self._set(np.asarray(q, dtype=float))
        mujoco.mj_forward(self.model, self.data)
        return self._site_R()

    # -- the inverse problem -------------------------------------------------

    def _residual(self, target_R: np.ndarray, q: np.ndarray) -> np.ndarray:
        """The rotation error (world frame) of `q` against `target_R`."""
        R = self.head_orientation(q)
        return Rotation.from_matrix(target_R @ R.T).as_rotvec()

    def seed(self, target_R: np.ndarray, split: float = 0.5,
             branch: int = 0) -> np.ndarray:
        """A starting guess for the solver.

        Each head joint is a pure rotation about a distinct axis, so the
        head's relative orientation splits cleanly in the small-angle limit:
        pitch = head_pitch - neck_pitch (the two are geared in OPPOSITE
        directions), yaw = head_yaw, roll = -head_roll. Inverting the
        target's own Euler angles therefore gives a guess that is already
        inside the joint ranges.

        Without it the damped least squares walks into a corner where a
        saturated joint cancels the step: it stalls tens of degrees away
        from a target the head CAN reach.

        `split` is how much of the pitch the neck takes (0 = all in the
        head, 1 = all in the neck); the two are geared oppositely, so the
        same pitch can be reached either way, and the two basins are not
        the same. `branch` picks one of the two Euler decompositions of the
        target, which differ by a 180 degree yaw and a flipped pitch.
        """
        yaw, pitch, roll = Rotation.from_matrix(target_R).as_euler("ZYX")
        if branch:
            yaw, pitch, roll = yaw + np.pi, np.pi - pitch, roll + np.pi
        # neck_pitch and head_pitch share the pitch between them.
        lo_n, hi_n = float(self.lo[0]), float(self.hi[0])
        lo_h, hi_h = float(self.lo[1]), float(self.hi[1])
        a, b = max(lo_n, lo_h - pitch), min(hi_n, hi_h - pitch)
        if a <= b:
            neck = float(np.clip(self.q_home[0] + split * 0.5 * (b - a), a, b))
        else:
            neck = float(np.clip(self.q_home[0], lo_n, hi_n))
        head = float(np.clip(neck + pitch, lo_h, hi_h))
        q = np.array([
            neck,
            head,
            float(np.clip(yaw, self.lo[2], self.hi[2])),
            float(np.clip(-roll, self.lo[3], self.hi[3])),
        ])
        return np.clip(q, self.lo, self.hi)

    def _dls(self, target_R: np.ndarray, q0: np.ndarray, iters: int = 60,
             damping: float = 1e-3) -> tuple[np.ndarray, float]:
        """Damped least squares with a limit-aware active set."""
        q = np.clip(np.asarray(q0, dtype=float), self.lo, self.hi)
        n = len(HEAD_JOINTS)
        free = np.ones(n, bool)
        lam = damping
        for _ in range(iters):
            err = self._residual(target_R, q)
            if np.linalg.norm(err) < 1e-4:
                break
            J = self._axes_world()
            dq = np.zeros(n)
            # A joint sitting ON its limit and pushed further out is pinned:
            # leaving it in the solve cancels the whole step and the solver
            # stalls. Pin it and re-solve for the rest.
            for _try in range(n + 1):
                if not free.any():
                    break
                Jf = J[:, free]
                dqf = Jf.T @ np.linalg.solve(Jf @ Jf.T + (lam ** 2) * np.eye(3), err)
                pinned = False
                for i, k in enumerate(np.flatnonzero(free)):
                    if q[k] >= self.hi[k] - 1e-9 and dqf[i] > 0:
                        free[k] = False
                        pinned = True
                    elif q[k] <= self.lo[k] + 1e-9 and dqf[i] < 0:
                        free[k] = False
                        pinned = True
                if not pinned:
                    dq[free] = dqf
                    break
            lam = max(1e-4, lam * (0.9 if np.linalg.norm(err) < 0.3 else 1.05))
            q = np.clip(q + dq, self.lo, self.hi)
        return q, float(np.linalg.norm(self._residual(target_R, q)))

    def _polish(self, target_R: np.ndarray, q0: np.ndarray) -> tuple[np.ndarray, float]:
        """A bounded trust-region polish, for the cases the DLS cannot finish."""
        try:
            out = least_squares(lambda q: self._residual(target_R, q),
                                np.clip(q0, self.lo, self.hi),
                                bounds=(self.lo, self.hi),
                                xtol=1e-12, ftol=1e-12, gtol=1e-12)
        except Exception:  # noqa: BLE001 - a failed polish must not lose the solve
            return q0, float(np.linalg.norm(self._residual(target_R, q0)))
        q = np.clip(out.x, self.lo, self.hi)
        return q, float(np.linalg.norm(self._residual(target_R, q)))

    def solve(self, target_R: np.ndarray, q_init: np.ndarray | None = None,
              iters: int = 60, damping: float = 1e-3) -> tuple[np.ndarray, float]:
        """Joint values that put the look frame closest to `target_R`.

        Returns (q, residual_radians). The residual is the geodesic angle
        between the achieved and the target orientation.
        """
        seeds = [self.seed(target_R, 0.5, 0), self.seed(target_R, 0.5, 1),
                 self.seed(target_R, 0.0, 0), self.seed(target_R, 1.0, 0)]
        if q_init is not None:
            # The warm start (the previous frame) is almost always the best
            # one, so try it alone first and only pay for the others if it
            # did not land on the target.
            cand = self._dls(target_R, np.asarray(q_init, dtype=float), iters, damping)
            if cand[1] <= 0.03:
                return cand
            seeds.insert(0, np.asarray(q_init, dtype=float))
        best: tuple[np.ndarray, float] | None = None
        for s in seeds:
            cand = self._dls(target_R, s, iters, damping)
            if best is None or cand[1] < best[1]:
                best = cand
        assert best is not None
        # The DLS is a local method; where it does not land on the target,
        # a bounded trust-region solver on the same residual finishes it --
        # started from more than one seed, because the rotation landscape
        # has several basins and the target's Euler branch decides which
        # one a start lands in.
        if best[1] > 0.03:                      # ~1.7 degrees
            for s in [best[0]] + seeds:
                polished = self._polish(target_R, s)
                if polished[1] < best[1]:
                    best = polished
                if best[1] <= 0.01:
                    break
        return best

    def solve_series(self, targets: np.ndarray, q_init: np.ndarray | None = None):
        """Solve a sequence of orientations, warm-starting each from the last.

        Returns (qs (N, 4), residuals (N,)).
        """
        n = len(targets)
        qs = np.zeros((n, len(HEAD_JOINTS)))
        res = np.zeros(n)
        q = None if q_init is None else np.array(q_init, dtype=float)
        for i in range(n):
            q, r = self.solve(targets[i], q_init=q)
            qs[i] = q
            res[i] = r
        return qs, res
