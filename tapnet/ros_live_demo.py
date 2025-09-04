

"""Video Demo Gemini for Online TAPIR."""

import time
import cv2, os
import jax
import jax.numpy as jnp
import numpy as np
from tapnet.models import tapir_model
from tapnet.utils import model_utils
from tapnet.gemini_pointing import GeminiPointer

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import matplotlib.pyplot as plt

import rospy
from omegaconf import OmegaConf

import numpy as np
import cv2, os, json, time
from cv_bridge import CvBridge, CvBridgeError

from perception import RgbdSensorFactory
from perception.camera_intrinsics import CameraIntrinsics

from autolab_core import RigidTransform

from pynput import keyboard

stop_recording = False
def on_press(key):
    global stop_recording
    try:
        if key.char == 'q':
            print("Key 'q' pressed. Stopping recording...")
            stop_recording = True
            return False  # Stop listener
    except AttributeError:
        pass  # Special keys like ctrl, etc.


class Perception():
  def __init__(self, cfg=None):
    self.cfg = cfg
    self.bridge = CvBridge()
    self.sensor_name = list(cfg.sensors.keys())[0]
    self.sensor_config = cfg.sensors[self.sensor_name].sensor_config
    self.azure_kinect_intrinsics = CameraIntrinsics.load(cfg.sensors[self.sensor_name].intrinsics_file)
    self.azure_kinect_to_world_transform = RigidTransform.load(cfg.sensors[self.sensor_name].extrinsics_tf)

    self.setup_perception()

  def setup_perception(self):
    self.sensor_config['frame'] = self.sensor_name
    self.sensor = RgbdSensorFactory.sensor(self.sensor_config.type, self.sensor_config)
    self.sensor.start()

def get_colormap_colors(num_colors, cmap_name='tab10'):
  cmap = plt.get_cmap(cmap_name)
  colors = [tuple(int(c * 255) for c in cmap(i % cmap.N)[:3]) for i in range(num_colors)]
  return colors

def save_video_from_images(bgr_imgs, output_path, fps=30):

  height, width = bgr_imgs[0].shape[:2]
  fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Or 'avc1', 'H264' if supported

  out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

  for img in bgr_imgs:
    out.write(img)
  out.release()
  print(f"Saved video to {output_path}")


def get_labeled_img(img, points, colors):
  # Draw circles at each point
  for pt, color in zip(points, colors):
    cv2.circle(img, (pt[0], pt[1]), 5, color, -1)
  return img


def load_checkpoint(checkpoint_path):
  ckpt_state = np.load(checkpoint_path, allow_pickle=True).item()
  return ckpt_state["params"], ckpt_state["state"]

print("Loading checkpoint...")
# --------------------
# Load checkpoint and initialize
params, state = load_checkpoint(
    "tapnet/checkpoints/causal_tapir_checkpoint.npy"
)

tapir = tapir_model.ParameterizedTAPIR(
    params=params,
    state=state,
    tapir_kwargs=dict(
        use_causal_conv=True, bilinear_interp_with_depthwise_conv=False
    ),
)


def online_model_init(frames, points):
  feature_grids = tapir.get_feature_grids(frames, is_training=False)
  features = tapir.get_query_features(
      frames,
      is_training=False,
      query_points=points,
      feature_grids=feature_grids,
  )
  return features


def online_model_predict(frames, features, causal_context):
  """Compute point tracks and occlusions given frames and query points."""
  feature_grids = tapir.get_feature_grids(frames, is_training=False)
  trajectories = tapir.estimate_trajectories(
      frames.shape[-3:-1],
      is_training=False,
      feature_grids=feature_grids,
      query_features=features,
      query_points_in_video=None,
      query_chunk_size=64,
      causal_context=causal_context,
      get_causal_context=True,
  )
  causal_context = trajectories["causal_context"]
  del trajectories["causal_context"]
  return {k: v[-1] for k, v in trajectories.items()}, causal_context


print("Welcome to the TAPIR live demo.")
print("Please note that if the framerate is low (<~12 fps), TAPIR performance")
print("may degrade and you may need a more powerful GPU.")

print("Creating model...")
online_init_apply = jax.jit(online_model_init)

online_predict_apply = jax.jit(online_model_predict)

print("Loading video...")
# --------------------
# Start point tracking

cfg_path = '/home/saumyas/franka/frankapy/cfg/grounding_dino_pick.yaml'
cfg = OmegaConf.load(cfg_path)

rospy.init_node('tracking_points', anonymous=True) # use when not using franka Arm
percept = Perception(cfg=cfg)

rgb, depth, _ = percept.sensor.frames()
frame = rgb.rgb2bgr().data

out_folder = '/home/saumyas/Projects/IAM-Vision/tapnet/outputs/media'

points_from_live_demo = np.load(os.path.join(out_folder, "real_time_points.npy"))

NUM_POINTS = len(points_from_live_demo)

have_point = [False] * NUM_POINTS
query_features = None
causal_state = None
next_query_idx = 0


print("Compiling jax functions (this may take a while...)")
# --------------------
# Call one time to compile
query_points = jnp.zeros([NUM_POINTS, 3], dtype=jnp.float32)
_ = online_init_apply(
    frames=model_utils.preprocess_frames(frame[None, None]),
    points=query_points[None, 0:1],
)

jax.block_until_ready(query_features)
query_features = online_init_apply(
    frames=model_utils.preprocess_frames(frame[None, None]),
    points=query_points[None, :],
)

causal_state = tapir.construct_initial_causal_state(
    NUM_POINTS, len(query_features.resolutions) - 1
)

prediction, causal_state = online_predict_apply(
    frames=model_utils.preprocess_frames(frame[None, None]),
    features=query_features,
    causal_context=causal_state,
)

jax.block_until_ready(prediction["tracks"])

t = time.time()
step_counter = 0

colors = get_colormap_colors(NUM_POINTS, cmap_name='tab10')
n_calib_frames_per_point = 10
for query_point in points_from_live_demo:
  rgb, _, _ = percept.sensor.frames()
  frame = rgb.rgb2bgr().data
  query_points = jnp.array((0,) + tuple(query_point), dtype=jnp.float32)
  init_query_features = online_init_apply(
    frames=model_utils.preprocess_frames(frame[None, None]),
    points=query_points[None, None],
  )
  query_features, causal_state = tapir.update_query_features(
    query_features=query_features,
    new_query_features=init_query_features,
    idx_to_update=np.array([next_query_idx]),
    causal_state=causal_state,
  )
  have_point[next_query_idx] = True
  next_query_idx = (next_query_idx + 1) % NUM_POINTS
  for _ in range(n_calib_frames_per_point):
    prediction, causal_state = online_predict_apply(
        frames=model_utils.preprocess_frames(frame[None, None]),
        features=query_features,
        causal_context=causal_state,
    )
    rgb, _, _ = percept.sensor.frames()
    frame = rgb.rgb2bgr().data

cv2.namedWindow("Point Tracking", cv2.WINDOW_NORMAL)

# Start the listener in a non-blocking thread
listener = keyboard.Listener(on_press=on_press)
listener.start()
print("Tracking... Press 'q' to stop.")

rgb_labeled_imgs = []
while not stop_recording:
  rgb, _, _ = percept.sensor.frames()
  frame = rgb.rgb2bgr().data
  prediction, causal_state = online_predict_apply(
    frames=model_utils.preprocess_frames(frame[None, None]),
    features=query_features,
    causal_context=causal_state,
  )
  track = prediction["tracks"][0, :, 0]
  occlusion = prediction["occlusion"][0, :, 0]
  expected_dist = prediction["expected_dist"][0, :, 0]
  visibles = model_utils.postprocess_occlusions(occlusion, expected_dist)
  track = np.round(track)
  for j, _ in enumerate(have_point):
    if visibles[j] and have_point[j]:
      cv2.circle(frame, (int(track[j, 0]), int(track[j, 1])), 5, colors[j], -1)
  plot_points = [(int(_t[0]), int(_t[1])) for _t in track]
  cv2.imshow("Point Tracking", frame[:, ::-1])
  rgb_labeled_imgs.append(get_labeled_img(frame, plot_points, colors))
  
  step_counter += 1
  if time.time() - t > 5:
    print(f"{step_counter/(time.time()-t)} frames per second")
    t = time.time()
    step_counter = 0

cv2.destroyWindow("Point Tracking")
save_video_from_images(rgb_labeled_imgs, os.path.join(out_folder, f'tracked_video_live_demo.mp4'))