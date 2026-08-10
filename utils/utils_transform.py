'''
# --------------------------------------------
# useful transformation functions
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
# Jiaxi Jiang (https://jiaxi-jiang.com/)
# Sensing, Interaction & Perception Lab,
# Department of Computer Science, ETH Zurich
'''
import numpy as np
from torch.nn import functional as F
from human_body_prior.tools import tgm_conversion as tgm
from human_body_prior.tools.rotation_tools import aa2matrot,local2global_pose,matrot2aa

import torch


def bgs(d6s):
    d6s = d6s.reshape(-1, 2, 3).permute(0, 2, 1)
    bsz = d6s.shape[0]
    b1 = F.normalize(d6s[:,:,0], p=2, dim=1)
    a2 = d6s[:,:,1]
    c = torch.bmm(b1.view(bsz,1,-1),a2.view(bsz,-1,1)).view(bsz,1)*b1
    b2 = F.normalize(a2-c,p=2,dim=1)
    b3=torch.cross(b1,b2,dim=1)
    return torch.stack([b1,b2,b3],dim=-1)

def matrot2sixd(pose_matrot):
    '''
    :param pose_matrot: Nx3x3
    :return: pose_6d: Nx6
    '''
    pose_6d = torch.cat([pose_matrot[:,:3,0], pose_matrot[:,:3,1]], dim=1)
    return pose_6d


def aa2sixd(pose_aa):
    '''
    :param pose_aa Nx3
    :return: pose_6d: Nx6
    '''
    pose_matrot = aa2matrot(pose_aa)
    pose_6d = matrot2sixd(pose_matrot)
    return pose_6d

def sixd2matrot(pose_6d):
    '''
    :param pose_6d: Nx6
    :return: pose_matrot: Nx3x3
    '''
    # Gram-Schmidt orthonormalization (Zhou et al. 2019); required when pose_6d
    # is not guaranteed to be the first two columns of a valid rotation matrix
    # (e.g. raw network output).
    return bgs(pose_6d)

def sixd2aa(pose_6d, batch = False):
    '''
    :param pose_6d: Nx6
    :return: pose_aa: Nx3
    '''
    if batch:
        B,J,C = pose_6d.shape
        pose_6d = pose_6d.reshape(-1,6)
    pose_matrot = sixd2matrot(pose_6d)
    pose_aa = matrot2aa(pose_matrot)
    if batch:
        pose_aa = pose_aa.reshape(B,J,3)
    return pose_aa

def sixd2quat(pose_6d):
    '''
    :param pose_6d: Nx6
    :return: pose_quaternion: Nx4
    '''
    pose_mat = sixd2matrot(pose_6d)
    pose_mat_34 = torch.cat((pose_mat, torch.zeros(pose_mat.size(0), pose_mat.size(1), 1)), dim=-1)
    pose_quaternion = tgm.rotation_matrix_to_quaternion(pose_mat_34)
    return pose_quaternion

def quat2aa(pose_quat):
    '''
    :param pose_quat: Nx4
    :return: pose_aa: Nx3
    '''
    return tgm.quaternion_to_angle_axis(pose_quat)

def aa2quat(aa):
    '''
    :param pose_quat: Nx3
    :return: pose_aa: Nx4
    '''
    return tgm.angle_axis_to_quaternion(aa)


def matrot2mat4x4(R, t):
    ''' Creates a batch of transformation matrices
        Args:
            - R: BxJx3x3 array of a batch of rotation matrices
            - t: BxJx3 array of a batch of translation vectors
        Returns:
            - T: BxJx4x4 Transformation matrix
    '''
    # No padding left or right, only add an extra row
    return torch.cat([F.pad(R, [0, 0, 0, 1, 0, 0]),
                      F.pad(t[:, :, :, None], [0, 0, 0, 1, 0, 0], value=1)], dim=-1)
