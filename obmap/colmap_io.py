"""Torch cameras + tracks -> a pycolmap.Reconstruction (for bundle adjustment)."""
# import pycolmap 
import numpy as np
import torch


def _build_pycolmap_intri(fidx, intrinsics, camera_type, extra_params=None):
    """
    Helper function to get camera parameters based on camera type.

    Args:
        fidx: Frame index
        intrinsics: Camera intrinsic parameters
        camera_type: Type of camera model
        extra_params: Additional parameters for certain camera types

    Returns:
        pycolmap_intri: NumPy array of camera parameters
    """
    if camera_type == "PINHOLE":
        pycolmap_intri = np.array(
            [intrinsics[fidx][0, 0], intrinsics[fidx][1, 1], intrinsics[fidx][0, 2], intrinsics[fidx][1, 2]]
        )
    elif camera_type == "SIMPLE_PINHOLE":
        focal = (intrinsics[fidx][0, 0] + intrinsics[fidx][1, 1]) / 2
        pycolmap_intri = np.array([focal, intrinsics[fidx][0, 2], intrinsics[fidx][1, 2]])
    elif camera_type == "SIMPLE_RADIAL":
        raise NotImplementedError("SIMPLE_RADIAL is not supported yet")
        focal = (intrinsics[fidx][0, 0] + intrinsics[fidx][1, 1]) / 2
        pycolmap_intri = np.array([focal, intrinsics[fidx][0, 2], intrinsics[fidx][1, 2], extra_params[fidx][0]])
    else:
        raise ValueError(f"Camera type {camera_type} is not supported yet")

    return pycolmap_intri

def batch_torch_matrix_to_pycolmap(
    points3d,
    extrinsics,
    intrinsics,
    tracks,
    image_size, frame_names,
    rgbs=None,
    shared_camera=False,
    camera_type="SIMPLE_PINHOLE",
):
    import pycolmap
    """
    points3d: Ntrack, 3
    extrinsics: Nimg, 3,4
    intrinsics: Nimg, 3,3
    tracks: List of Ntracks [(Tracklen, 3)] #x,y,imgi (colmap! +0.5)
    image_size: (w,h)
    COLMAP/pycolmap conventionally treats id 0/negative as "invalid/unset" in several places, so a camera_id of 0 is risky and worth verifying against your pycolmap version rather than assuming it works.
    We use camera_id starting from 1, and point3D_id starting from 1 (0 is invalid/unset).
    """

    Nimg, Ntrack = extrinsics.shape[0], len(points3d)
    extrinsics, intrinsics = extrinsics.cpu().numpy(), intrinsics.cpu().numpy()
    tracks = [track.cpu().numpy() if isinstance(track, torch.Tensor) else track for track in tracks]
    if isinstance(points3d, torch.Tensor):
        points3d = points3d.cpu().numpy()
    if rgbs is not None and isinstance(rgbs, torch.Tensor):
        rgbs = rgbs.cpu().numpy()
    # Reconstruction object, following the format of PyCOLMAP/COLMAP
    reconstruction = pycolmap.Reconstruction()

    camera = None
    # Set cameras and images
    for fidx in range(Nimg): #Start from 0!
        if camera is None or (not shared_camera):
            assert camera_type in ["PINHOLE", "SIMPLE_PINHOLE"], f"Unsupported camera type: {camera_type}"
            pycolmap_intri = _build_pycolmap_intri(fidx, intrinsics, camera_type)
            camera = pycolmap.Camera(
                model=camera_type, width=image_size[0], height=image_size[1], params=pycolmap_intri, camera_id=fidx+1
            )
            # add camera
            reconstruction.add_camera(camera)
            if True or pycolmap.__version__ == '3.13.0': #To check the version
                rig = pycolmap.Rig(rig_id=fidx+1)
                rig.add_ref_sensor(camera.sensor_id)
                reconstruction.add_rig(rig)
        # set image
        cam_from_world = pycolmap.Rigid3d(
            pycolmap.Rotation3d(extrinsics[fidx][:3, :3]), extrinsics[fidx][:3, 3]
        )  # Rot and Trans
        if True or pycolmap.__version__ == '3.13.0':
            image = pycolmap.Image(frame_id=fidx+1, image_id=fidx+1, camera_id=camera.camera_id, name=frame_names[fidx])
            #image.points2D = pycolmap.Point2DList(img_points2D_list[fidx])
            frame = pycolmap.Frame(frame_id=fidx+1, rig_id=rig.rig_id, rig_from_world=cam_from_world)
            frame.add_data_id(image.data_id)
            reconstruction.add_frame(frame)
            reconstruction.add_image(image)


    # build points2D for each frame first
    img_points2D_list = [[] for _ in range(Nimg)]  # List of Nimg, each is a list of Point2D objects
    tracks_ = []
    for pi in range(Ntrack):
        track_ = pycolmap.Track()
        for track in tracks[pi]:
            img_id = int(track[2])
            img_points2D_list[img_id].append(pycolmap.Point2D(track[:2])) #point3D_id gets set by add_point3D below
            track_.add_element(img_id+1, len(img_points2D_list[img_id]) - 1) #Point2D will start from 0!
        tracks_.append(track_)

    #Add points2D to each image before linking point3Ds to them
    for fidx in range(Nimg):
        reconstruction.images[fidx+1].points2D = pycolmap.Point2DList(img_points2D_list[fidx])

    for pi in range(Ntrack):
        reconstruction.add_point3D(points3d[pi], tracks_[pi], np.zeros(3) if rgbs is None else rgbs[pi])

    return reconstruction
