"""Small geometry helpers shared by every stage.

Conventions: OpenCV cameras, `w2c` = world-to-camera (N, 3, 4), `c2w` its inverse,
intrinsics K with pixel centres at integer coordinates. A Sim(3) is a (3, 4) matrix [sR | t].
"""
import numpy as np
import torch


def closed_form_inverse_se3(se3, R=None, T=None):
    """
    Compute the inverse of each 4x4 (or 3x4) SE3 matrix in a batch.

    If `R` and `T` are provided, they must correspond to the rotation and translation
    components of `se3`. Otherwise, they will be extracted from `se3`.

    Args:
        se3: Nx4x4 or Nx3x4 array or tensor of SE3 matrices.
        R (optional): Nx3x3 array or tensor of rotation matrices.
        T (optional): Nx3x1 array or tensor of translation vectors.

    Returns:
        Inverted SE3 matrices with the same type and device as `se3`.

    Shapes:
        se3: (N, 4, 4)
        R: (N, 3, 3)
        T: (N, 3, 1)
    """
    # Check if se3 is a numpy array or a torch tensor
    is_numpy = isinstance(se3, np.ndarray)

    # Validate shapes
    if se3.shape[-2:] != (4, 4) and se3.shape[-2:] != (3, 4):
        raise ValueError(f"se3 must be of shape (N,4,4), got {se3.shape}.")

    REMOVE_BATCH_DIM = False
    if se3.ndim == 2:
        se3 = se3[None, :, :]  # Add batch dimension
        REMOVE_BATCH_DIM = True
    # Extract R and T if not provided
    if R is None:
        R = se3[:, :3, :3]  # (N,3,3)
    if T is None:
        T = se3[:, :3, 3:]  # (N,3,1)

    # Transpose R
    if is_numpy:
        # Compute the transpose of the rotation for NumPy
        R_transposed = np.transpose(R, (0, 2, 1))
        # -R^T t for NumPy
        top_right = -np.matmul(R_transposed, T)
        inverted_matrix = np.tile(np.eye(4), (len(R), 1, 1))
    else:
        R_transposed = R.transpose(1, 2)  # (N,3,3)
        top_right = -torch.bmm(R_transposed, T)  # (N,3,1)
        inverted_matrix = torch.eye(4, 4)[None].repeat(len(R), 1, 1)
        inverted_matrix = inverted_matrix.to(R.dtype).to(R.device)

    inverted_matrix[:, :3, :3] = R_transposed
    inverted_matrix[:, :3, 3:] = top_right

    if REMOVE_BATCH_DIM:
        inverted_matrix = inverted_matrix[0]
    return inverted_matrix


def closed_form_inverse_K(K):
    ndim = K.ndim
    if K.ndim == 2:
        K = K[None,:,:]
    S, _, _ = K.shape
    assert K[...,0,1].sum()<1e-3 and K[...,1,0].sum()<1e-3, "K must be in linear camera model format"
    assert K[...,2,0].sum()<1e-3 and K[...,2,1].sum()<1e-3 and K[...,2,2].mean()<1+1e-3, "K must be in linear camera model format"
    fx = K[...,0,0]
    fy = K[...,1,1]
    cx = K[...,0,2]
    cy = K[...,1,2]
    K_inv = torch.zeros_like(K)
    K_inv[...,0,0] = 1.0/fx
    K_inv[...,1,1] = 1.0/fy
    K_inv[...,0,2] = -cx/fx
    K_inv[...,1,2] = -cy/fy
    K_inv[...,2,2] = 1.0
    if ndim ==2:
        K_inv = K_inv[0]
    return K_inv


def homo(x):
    ones = torch.ones_like(x[...,-1:])
    homo_x = torch.cat([x,ones],axis=-1)
    return homo_x


def transform_points_sim3d(
    sim3d_mat,
    points,
):
    #Sim3d (3,4)
    is_numpy = isinstance(points, np.ndarray)
    if isinstance(points, np.ndarray):
        points = torch.from_numpy(points)
    if isinstance(sim3d_mat, np.ndarray):
        sim3d_mat = torch.from_numpy(sim3d_mat)
    points_homo = homo(points)
    points_shape0 = points.shape
    points_transformed = torch.einsum('ij,nj->ni', sim3d_mat, points_homo.reshape(-1,4))
    points_transformed = points_transformed.reshape(points_shape0)
    if is_numpy:
        points_transformed = points_transformed.cpu().numpy()
    return points_transformed


def transform_extrinsics_sim3d(
    sim3d_mat,
    extrinsics,
):
    is_numpy = isinstance(extrinsics, np.ndarray)
    if isinstance(extrinsics, np.ndarray):
        extrinsics = torch.from_numpy(extrinsics)
    if isinstance(sim3d_mat, np.ndarray):
        sim3d_mat = torch.from_numpy(sim3d_mat)
    #extrinsics is the w2c camera
    scale = torch.norm(sim3d_mat[0,:3], dim=0)
    R = sim3d_mat[:3,:3]/scale
    T = sim3d_mat[:3,3]#/scale
    R1 = extrinsics[...,:3,:3]
    T1 = extrinsics[...,:3,3]
    R2 = R1@R.T
    T2 = scale*T1 - R2@T
    extrinsics_aligned = torch.cat([R2, T2.unsqueeze(-1)], axis=-1) #B,3,4
    if is_numpy:
        extrinsics_aligned = extrinsics_aligned.cpu().numpy()
    return extrinsics_aligned


def unproject_depth_map_to_point_map_torch(depth_map, extrinsics_cam, intrinsics_cam, eps=1e-4):
    """
    Unproject a batch of depth maps to 3D world coordinates, and reset invalid points to zero.
    
    Args:
        depth_map (torch.tensor): Batch of depth maps of shape (S, H, W, 1) or (S, H, W)
        extrinsics_cam (torch.tensor): Batch of camera extrinsic matrices of shape (S, 3, 4)
        intrinsics_cam (torch.tensor): Batch of camera intrinsic matrices of shape (S, 3, 3)
    """
    S, H, W = depth_map.shape[:3]
    if depth_map.ndim == 3:
        depth_map = depth_map.unsqueeze(-1)

    point_mask = depth_map[...,0] > 1e-4 #S,H,W

    u, v = torch.meshgrid(
        torch.arange(W, device=depth_map.device),
        torch.arange(H, device=depth_map.device),
        indexing="xy",
    ) #For open cv convention, uv refers to the pixel center now
    uv = torch.stack((u, v), dim=-1).float().unsqueeze(0).repeat(S,1,1,1)  #(S,H,W,2)
    uv_homo = homo(uv) #S,H,W,3
    Kinv = closed_form_inverse_K(intrinsics_cam)  #(S,3,3)
    ray_d = torch.einsum("sij,shwj->shwi", Kinv, uv_homo) # (S,h,w,3)
    cam_pts = depth_map.repeat(1,1,1,3)*ray_d # (S,h,w,1)
    c2w = closed_form_inverse_se3(extrinsics_cam) #(S,3,4) or (S,4,4)
    world_pts = torch.einsum('sij,shwj->shwi', c2w, homo(cam_pts))[...,:3] #S,3
    world_pts[~point_mask] = 0
    return world_pts



def umeyama_alignment(B, A, mask=None, max_error=0.03, random_seed=0):
    import pycolmap
    if mask is None:
        mask = torch.ones_like(A[:,0], dtype=torch.bool)
    if not isinstance(A, np.ndarray):
        src = A[mask].cpu().numpy()
    else:
        src = A[mask]
    if not isinstance(B, np.ndarray):
        tgt = B[mask].cpu().numpy()
    else:
        tgt = B[mask]
    while True:
        estimation_options = pycolmap.RANSACOptions(max_error=max_error, min_inlier_ratio=0.8) #In pycolmap, the maxerror in align-via-points is 0.005 and the min_inlier_ratio=0.9
        estimation_options.random_seed = random_seed
        #print('Running robust alignment via points with max_error:', max_error)
        sim3d = pycolmap.estimate_sim3d_robust(src, tgt, estimation_options=estimation_options)
        if sim3d is None:
            if max_error > 0.3:
                print(f"Aligning points failed, max_error is too large: {max_error}, give up using robust alignment")
                sim3d = pycolmap.estimate_sim3d(src, tgt) # Use non-robust alignment
                break
            else:
                max_error *= 3
                print(f"Aligning points failed, increasing max_error to {max_error}")
        else:
            break
    #Do some reshaping
    Ashape0 = A.shape
    if len(A.shape)!=2:
        A = A.reshape(-1,3)
    if len(B.shape)!=2:
        B = B.reshape(-1,3)
    if sim3d is None:
        A_aligned = A
        sim3d_mat = torch.eye(4, device=A.device).float()[:3,:]
    else:
        A_homo = torch.cat([A, torch.ones_like(A[:,-1:])], axis=1)
        sim3d_mat = torch.from_numpy(sim3d['tgt_from_src'].matrix()).to(A_homo.device).float()
        A_aligned = torch.einsum('ij,nj->ni', sim3d_mat, A_homo)
    A_aligned = A_aligned.reshape(Ashape0)
    return A_aligned, sim3d_mat



def build_pred_gravity_aligned_sim3(gravity_pi3x: np.ndarray) -> np.ndarray:
    """Build 3×4 rotation-only Sim3 (scale=1, t=0) from Pi3X world → gravity-aligned coords.

    In the output frame: z-axis = -gravity_pi3x (predicted up direction).
    Horizontal axes are chosen arbitrarily (Gram-Schmidt from z).
    This is the predicted analogue of transform_to_gravity_ealigned.bin (which uses GT Sim3).
    """
    pred_z = -np.asarray(gravity_pi3x, np.float64)
    pred_z = pred_z / (np.linalg.norm(pred_z) + 1e-8)
    arb = np.array([1.0, 0.0, 0.0])
    if abs(float(arb @ pred_z)) > 0.9:
        arb = np.array([0.0, 1.0, 0.0])
    pred_x = np.cross(arb, pred_z)
    pred_x /= np.linalg.norm(pred_x) + 1e-8
    pred_y = np.cross(pred_z, pred_x)
    pred_y /= np.linalg.norm(pred_y) + 1e-8
    # Rows of R map Pi3X basis vectors to new gravity-aligned basis
    R = np.stack([pred_x, pred_y, pred_z], axis=0)   # (3, 3)
    return np.concatenate([R, np.zeros((3, 1))], axis=1).astype(np.float32)  # (3, 4)
