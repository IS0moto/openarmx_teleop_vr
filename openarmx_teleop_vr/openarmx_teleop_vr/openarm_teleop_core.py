import numpy as np
import pinocchio as pin
import os
from typing import Optional, List, Dict, Tuple

class PoseInput:
    def __init__(self, pos=None, quat=None):
        self.pos = np.array(pos if pos is not None else [0.0, 0.0, 0.0])
        self.quat = np.array(quat if quat is not None else [0.0, 0.0, 0.0, 1.0]) # xyzw

class RelativeTeleopInputFrame:
    def __init__(self):
        self.left_pose = PoseInput()
        self.right_pose = PoseInput()
        self.left_grip = 0.0
        self.right_grip = 0.0
        self.left_trigger = 0.0
        self.right_trigger = 0.0

class AbsoluteTeleopInputFrame:
    def __init__(self):
        self.head_pose = PoseInput()
        self.left_pose = PoseInput()
        self.right_pose = PoseInput()
        self.left_grip = 0.0
        self.right_grip = 0.0
        self.left_trigger = 0.0
        self.right_trigger = 0.0
        self.mode_selected = None

class TeleopConfig:
    def __init__(self, **kwargs):
        self.grip_threshold = kwargs.get("grip_threshold", 0.5)
        self.max_delta_m = kwargs.get("max_delta_m", 0.3)
        self.ik_damping = kwargs.get("ik_damping", 0.05)
        self.ik_max_iterations = kwargs.get("ik_max_iterations", 10)
        self.ik_convergence_tol = kwargs.get("ik_convergence_tol", 1e-4)
        for k, v in kwargs.items():
            setattr(self, k, v)

class TeleopResult:
    def __init__(self):
        self.active_mode = None
        self.target_q = None
        self.left_active = False
        self.right_active = False
        self.waiting_for_joint_states = False
        self.calibration_required = False

class OpenArmIKCore:
    def __init__(self, urdf_r: str, urdf_l: str):
        # Load Pinocchio models
        self.model_r = pin.buildModelFromUrdf(urdf_r)
        self.data_r = self.model_r.createData()
        self.model_l = pin.buildModelFromUrdf(urdf_l)
        self.data_l = self.model_l.createData()
        
        self.ee_frame_r = "openarm_right_hand"
        self.ee_frame_l = "openarm_left_hand"
        
        self.id_ee_r = self.model_r.getFrameId(self.ee_frame_r)
        self.id_ee_l = self.model_l.getFrameId(self.ee_frame_l)

        # Mock ik_solver attribute used by node
        class MockIKSolver:
            def __init__(self, mr, ml):
                # Ensure they are numpy arrays
                self.q_upper = np.array(mr.upperPositionLimit)
                self.q_lower = np.array(mr.lowerPositionLimit)
        
        self.ik_solver = MockIKSolver(self.model_r, self.model_l)

        # Robust Joint Mapping
        def get_joint_ids(model, side):
            ids = []
            for i in range(1, 8):
                name = f"openarm_{side}_joint{i}"
                if model.existJointName(name):
                    joint_id = model.getJointId(name)
                    ids.append(model.joints[joint_id].idx_q)
            return ids

        self.q_idx_l = get_joint_ids(self.model_l, "left")
        self.q_idx_r = get_joint_ids(self.model_r, "right")
        
        # Fallback if names not found (original logic)
        if len(self.q_idx_l) < 7: self.q_idx_l = list(range(0, 7))
        if len(self.q_idx_r) < 7: self.q_idx_r = list(range(7, 14))

        # Teleop State
        self.q_current = np.zeros(self.model_l.nq)
        self.joint_names = []
        
        # Anchors for relative mode
        self.anchor_active_r = False
        self.anchor_active_l = False
        self.anchor_robot_pos_r = np.zeros(3)
        self.anchor_robot_quat_r = np.array([0,0,0,1])
        self.anchor_vr_pos_r = np.zeros(3)
        self.anchor_vr_quat_r = np.array([0,0,0,1])

        self.anchor_robot_pos_l = np.zeros(3)
        self.anchor_robot_quat_l = np.array([0,0,0,1])
        self.anchor_vr_pos_l = np.zeros(3)
        self.anchor_vr_quat_l = np.array([0,0,0,1])

        self.absolute_mode_selected = "relative" # Default

    def update_joint_states(self, names: List[str], positions: List[float]):
        self.joint_names = names
        self.q_current = np.array(positions)

    def update_absolute_mode(self, mode: str):
        self.absolute_mode_selected = mode

    def calibrate_absolute(self, frame: AbsoluteTeleopInputFrame):
        return True

    def step(self, relative: RelativeTeleopInputFrame, absolute: AbsoluteTeleopInputFrame) -> TeleopResult:
        result = TeleopResult()
        
        if self.q_current is None or len(self.q_current) < self.model_l.nq:
            result.waiting_for_joint_states = True
            return result

        result.active_mode = "relative"
        target_q = self.q_current.copy()

        # Right Arm Logic
        if relative.right_grip > 0.5:
            result.right_active = True
            if not self.anchor_active_r:
                # Set Anchor
                pin.forwardKinematics(self.model_r, self.data_r, self.q_current)
                pin.updateFramePlacements(self.model_r, self.data_r)
                oMf = self.data_r.oMf[self.id_ee_r]
                self.anchor_robot_pos_r = oMf.translation.copy()
                self.anchor_robot_quat_r = pin.Quaternion(oMf.rotation).coeffs().copy()
                self.anchor_vr_pos_r = relative.right_pose.pos.copy()
                self.anchor_vr_quat_r = relative.right_pose.quat.copy()
                self.anchor_active_r = True
            
            delta_pos = relative.right_pose.pos - self.anchor_vr_pos_r
            target_pos = self.anchor_robot_pos_r + delta_pos
            
            # Orientation
            q_vr_curr = pin.Quaternion(relative.right_pose.quat[3], *relative.right_pose.quat[:3])
            q_vr_anch = pin.Quaternion(self.anchor_vr_quat_r[3], *self.anchor_vr_quat_r[:3])
            q_rb_anch = pin.Quaternion(self.anchor_robot_quat_r[3], *self.anchor_robot_quat_r[:3])
            
            q_delta = q_vr_curr * q_vr_anch.inverse()
            q_target = q_delta * q_rb_anch
            target_quat = q_target.coeffs() # xyzw
            
            target_q = self._solve_ik(self.model_r, self.data_r, self.id_ee_r, target_pos, target_quat, target_q, self.q_idx_r)
        else:
            self.anchor_active_r = False

        # Left Arm Logic
        if relative.left_grip > 0.5:
            result.left_active = True
            if not self.anchor_active_l:
                # Set Anchor
                pin.forwardKinematics(self.model_l, self.data_l, self.q_current)
                pin.updateFramePlacements(self.model_l, self.data_l)
                oMf = self.data_l.oMf[self.id_ee_l]
                self.anchor_robot_pos_l = oMf.translation.copy()
                self.anchor_robot_quat_l = pin.Quaternion(oMf.rotation).coeffs().copy()
                self.anchor_vr_pos_l = relative.left_pose.pos.copy()
                self.anchor_vr_quat_l = relative.left_pose.quat.copy()
                self.anchor_active_l = True
            
            delta_pos = relative.left_pose.pos - self.anchor_vr_pos_l
            target_pos = self.anchor_robot_pos_l + delta_pos
            
            # Orientation
            q_vr_curr = pin.Quaternion(relative.left_pose.quat[3], *relative.left_pose.quat[:3])
            q_vr_anch = pin.Quaternion(self.anchor_vr_quat_l[3], *self.anchor_vr_quat_l[:3])
            q_rb_anch = pin.Quaternion(self.anchor_robot_quat_l[3], *self.anchor_robot_quat_l[:3])
            
            q_delta = q_vr_curr * q_vr_anch.inverse()
            q_target = q_delta * q_rb_anch
            target_quat = q_target.coeffs() # xyzw
            
            target_q = self._solve_ik(self.model_l, self.data_l, self.id_ee_l, target_pos, target_quat, target_q, self.q_idx_l)
        else:
            self.anchor_active_l = False

        result.target_q = target_q
        return result

    def _solve_ik(self, model, data, frame_id, target_pos, target_quat, q_init, joint_indices):
        q = q_init.copy()
        eps = 1e-4
        IT_MAX = 15
        DT = 0.5 # Increased for faster convergence in few iterations
        damp = 1e-3

        for i in range(IT_MAX):
            pin.forwardKinematics(model, data, q)
            pin.updateFramePlacements(model, data)
            oMf = data.oMf[frame_id]
            
            # Position error
            err_pos = oMf.translation - target_pos
            
            # Orientation error
            if target_quat is not None:
                q_target = pin.Quaternion(target_quat[3], *target_quat[:3])
                q_curr = pin.Quaternion(oMf.rotation)
                # Compute error in local world aligned frame
                err_rot = pin.log3(q_curr.matrix().T @ q_target.matrix())
                # Re-project to world frame if using LOCAL_WORLD_ALIGNED Jacobian
                err_rot = oMf.rotation @ err_rot
                err = np.concatenate([err_pos, err_rot])
                rows = 6
            else:
                err = err_pos
                rows = 3
            
            if np.linalg.norm(err) < eps:
                break
            
            J = pin.computeFrameJacobian(model, data, q, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            J = J[:rows, :]
            
            # Damped Least Squares
            v = -J.T @ np.linalg.solve(J @ J.T + damp * np.eye(rows), err)
            
            v_masked = np.zeros(model.nv)
            for idx in joint_indices:
                if idx < len(v):
                    v_masked[idx] = v[idx]
                
            q = pin.integrate(model, q, v_masked * DT)
        
        return q
