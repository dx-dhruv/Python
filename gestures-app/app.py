import os
import time
import math
import random
import json
import threading
import cv2
import numpy as np
from flask import Flask, render_template, Response, request, jsonify
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

app = Flask(__name__)

# MediaPipe Setup
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, 'gestures', 'gesture_recognizer.task')
scores_file_path = os.path.join(script_dir, 'high_scores.json')

latest_result = None
result_lock = threading.Lock()

def result_callback(result: vision.GestureRecognizerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    with result_lock:
        latest_result = result

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.GestureRecognizerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=2,
    min_hand_detection_confidence=0.35,
    min_hand_presence_confidence=0.35,
    min_tracking_confidence=0.35,
    result_callback=result_callback
)

COLOR_PALETTE = {
    'yellow': (0, 255, 255),
    'red': (50, 50, 255),
    'blue': (255, 120, 0),
    'green': (0, 255, 120),
    'white': (240, 240, 240),
    'purple': (255, 0, 128),
    'orange': (0, 165, 255)
}

app_state = {
    'camera_on': True,
    'current_mode': 'home',
    'left_shape': 'cube',
    'right_shape': 'buckyball',
    'combine_hands': False,
    'active_color': 'green',
    'bar_style': 'straight',
    'bar_color': 'blue',
    'particle_speed': 1.0
}

drawn_3d_points = []
drawn_3d_paths = []
custom_cad_models = {}

high_scores = {
    "drive": {"name": "None", "score": 0},
    "laser": {"name": "None", "score": 0}
}

def load_high_scores():
    global high_scores
    if os.path.exists(scores_file_path):
        try:
            with open(scores_file_path, 'r') as f:
                high_scores = json.load(f)
        except Exception:
            pass

def save_high_scores():
    try:
        with open(scores_file_path, 'w') as f:
            json.dump(high_scores, f, indent=4)
    except Exception:
        pass

load_high_scores()


def safe_int_pt(pt):
    try:
        x = int(np.nan_to_num(pt[0], nan=0.0))
        y = int(np.nan_to_num(pt[1], nan=0.0))
        return (x, y)
    except Exception:
        return (0, 0)


def parse_obj_file(file_content, max_vertices=400):
    vertices, faces = [], []
    lines = file_content.decode('utf-8', errors='ignore').splitlines()
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'): continue
        parts = line.split()
        if parts[0] == 'v':
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == 'f':
            face = [int(p.split('/')[0]) - 1 for p in parts[1:] if p.split('/')[0]]
            if len(face) >= 3: faces.append(face)

    if not vertices: return np.array([]), []
    verts = np.array(vertices)

    if len(verts) > max_vertices:
        step = len(verts) // max_vertices
        verts = verts[::step]
        remapped_faces = []
        for f in faces:
            new_f = [idx // step for idx in f if (idx // step) < len(verts)]
            if len(new_f) >= 3: remapped_faces.append(new_f)
        faces = remapped_faces

    center = np.mean(verts, axis=0)
    verts -= center
    max_range = np.max(np.linalg.norm(verts, axis=1))
    if max_range > 0: verts /= max_range
    return verts, faces


sample_obj_data = """
v -1 -1 1
v 1 -1 1
v 1 1 1
v -1 1 1
v 0 0 -1
f 1 2 3 4
f 1 2 5
f 2 3 5
f 3 4 5
f 4 1 5
"""
custom_cad_models['sample_prism'] = parse_obj_file(sample_obj_data.encode('utf-8'))


# --- DRIVE MODE GAME ENGINE ---
class DriveGameEngine:
    def __init__(self, width=800, height=500):
        self.width = width
        self.height = height
        self.reset_game()

    def reset_game(self):
        self.score = 0
        self.speed_kmh = 60.0
        self.base_speed = 3.5
        self.distance_m = 0.0
        self.lives = 5
        self.minus_one_timer = 0
        self.game_over = False
        self.is_new_high_score = False
        self.player_name = ""
        self.car_x = self.width / 2.0
        self.car_target_x = self.width / 2.0
        self.steering_angle = 0.0
        self.road_offset = 0.0
        self.obstacles = []
        self.crash_particles = []
        self.exhaust_particles = []
        self.milestone_particles = []
        self.last_spawn = time.time()
        self.start_time = time.time()
        self.last_lane = 1
        self.flash_timer = 0
        self.milestone_tracker = 0

    def spawn_obstacle(self):
        lanes = [self.width * 0.28, self.width * 0.5, self.width * 0.72]
        next_lane_idx = (self.last_lane + random.choice([1, 2])) % 3
        self.last_lane = next_lane_idx
        
        x_pos = lanes[next_lane_idx]
        color = random.choice([(0, 255, 255), (0, 100, 255), (255, 50, 200), (0, 255, 120)])
        self.obstacles.append({
            'pos': np.array([float(x_pos), 180.0]),
            'scale': 0.2,
            'color': color,
            'lane': next_lane_idx
        })

    def trigger_crash_splash(self, pos):
        self.flash_timer = 12
        self.minus_one_timer = 20
        for _ in range(40):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(4, 16)
            color = random.choice([(0, 255, 255), (0, 100, 255), (255, 50, 50), (255, 255, 255)])
            self.crash_particles.append({
                'pos': np.array([float(pos[0]), float(pos[1])]),
                'vel': np.array([math.cos(angle) * speed, math.sin(angle) * speed - random.uniform(2, 5)]),
                'color': color,
                'size': random.randint(3, 6),
                'life': 1.0
            })

    def trigger_milestone_scatter(self):
        for _ in range(60):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(5, 20)
            self.milestone_particles.append({
                'pos': np.array([400.0, 250.0]),
                'vel': np.array([math.cos(angle) * speed, math.sin(angle) * speed]),
                'color': random.choice([(0, 255, 255), (0, 255, 120), (255, 255, 255), (255, 0, 150)]),
                'size': random.randint(3, 7),
                'life': 1.0
            })

    def update(self, steering_angle):
        updated_crash = []
        for p in self.crash_particles:
            p['pos'] += p['vel']
            p['life'] -= 0.05
            if p['life'] > 0: updated_crash.append(p)
        self.crash_particles = updated_crash

        updated_ms = []
        for mp_pt in self.milestone_particles:
            mp_pt['pos'] += mp_pt['vel']
            mp_pt['life'] -= 0.035
            if mp_pt['life'] > 0: updated_ms.append(mp_pt)
        self.milestone_particles = updated_ms

        if self.game_over: return

        self.steering_angle = float(np.nan_to_num(steering_angle))
        target_shift = (self.steering_angle / 45.0) * (self.width * 0.4)
        self.car_target_x = np.clip((self.width / 2.0) + target_shift, self.width * 0.20, self.width * 0.80)
        self.car_x += (self.car_target_x - self.car_x) * 0.25

        elapsed = time.time() - self.start_time
        current_speed = self.base_speed + (elapsed * 0.12)
        self.speed_kmh = 60.0 + (elapsed * 3.5)
        self.distance_m += (self.speed_kmh / 3.6) * 0.033 * 3.0
        self.score = int(self.distance_m * 2.0)

        if self.score >= (self.milestone_tracker + 1) * 1000:
            self.milestone_tracker += 1
            self.trigger_milestone_scatter()

        self.road_offset = (self.road_offset + current_speed * 2.5) % 40.0

        if random.random() < 0.6:
            self.exhaust_particles.append({
                'pos': np.array([self.car_x + random.uniform(-12, 12), float(self.height - 20)]),
                'vel': np.array([random.uniform(-1, 1), random.uniform(3, 6)]),
                'size': random.randint(3, 5),
                'life': 1.0
            })

        updated_exhaust = []
        for ep in self.exhaust_particles:
            ep['pos'] += ep['vel']
            ep['life'] -= 0.1
            if ep['life'] > 0: updated_exhaust.append(ep)
        self.exhaust_particles = updated_exhaust

        spawn_delay = max(0.7, 1.8 - (elapsed * 0.03))
        if time.time() - self.last_spawn > spawn_delay:
            self.spawn_obstacle()
            self.last_spawn = time.time()

        updated_obs = []
        for obs in self.obstacles:
            obs['pos'][1] += current_speed * (1.0 + obs['scale'] * 1.5)
            obs['scale'] = 0.2 + ((obs['pos'][1] - 180.0) / 270.0) * 0.8

            if obs['pos'][1] >= self.height - 110:
                obs_width = 70 * obs['scale']
                if abs(obs['pos'][0] - self.car_x) < (obs_width + 35):
                    self.lives -= 1
                    self.trigger_crash_splash(obs['pos'])
                    if self.lives <= 0:
                        self.game_over = True
                        if self.score > high_scores["drive"]["score"]:
                            self.is_new_high_score = True
                    continue

            if obs['pos'][1] <= self.height + 40:
                updated_obs.append(obs)

        self.obstacles = updated_obs


drive_engine = DriveGameEngine()


# --- LASER SHOOTER GAME ENGINE ---
class LaserGameEngine:
    def __init__(self, width=800, height=500):
        self.width = width
        self.height = height
        self.reset_game()

    def reset_game(self):
        self.score = 0
        self.lives = 5
        self.minus_one_timer = 0
        self.game_over = False
        self.is_new_high_score = False
        self.player_name = ""
        self.warning_timer = 0
        self.targets = []
        self.projectiles = []
        self.fragments = []
        self.milestone_particles = []
        self.last_spawn = time.time()
        self.last_shot_time = 0
        self.milestone_tracker = 0

    def spawn_target(self):
        speed_multiplier = 1.0 + (self.score // 500) * 0.35
        spawn_interval = max(0.45, 1.2 - (self.score // 500) * 0.15)

        if time.time() - self.last_spawn > spawn_interval and not self.game_over:
            x_pos = random.randint(60, self.width - 60)
            color = random.choice([(0, 255, 255), (255, 50, 255), (0, 255, 120), (255, 150, 0), (50, 180, 255)])
            speed = random.uniform(2.2, 4.5) * speed_multiplier
            size = random.randint(22, 35)
            self.targets.append({
                'pos': np.array([float(x_pos), -30.0]),
                'speed': speed, 'size': size, 'color': color, 'rot': 0.0
            })
            self.last_spawn = time.time()

    def fire_laser(self, start_pos, target_dir):
        if time.time() - self.last_shot_time > 0.18 and not self.game_over:
            norm_val = np.linalg.norm(target_dir)
            norm_dir = target_dir / norm_val if norm_val >= 1e-4 else np.array([0.0, -1.0])

            self.projectiles.append({
                'pos': np.array([float(start_pos[0]), float(start_pos[1])]),
                'vel': norm_dir * 32.0
            })
            self.last_shot_time = time.time()

    def create_shatter_effect(self, pos, color):
        for _ in range(25):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(3, 12)
            self.fragments.append({
                'pos': np.array([float(pos[0]), float(pos[1])]),
                'vel': np.array([math.cos(angle) * speed, math.sin(angle) * speed - random.uniform(1, 4)]),
                'color': color, 'size': random.randint(2, 4), 'life': 1.0, 'gravity': 0.45
            })

    def trigger_milestone_scatter(self):
        for _ in range(60):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(5, 20)
            self.milestone_particles.append({
                'pos': np.array([400.0, 250.0]),
                'vel': np.array([math.cos(angle) * speed, math.sin(angle) * speed]),
                'color': random.choice([(0, 255, 255), (0, 255, 120), (255, 255, 255), (255, 0, 150)]),
                'size': random.randint(3, 7),
                'life': 1.0
            })

    def update(self):
        if self.game_over: return
        self.spawn_target()

        updated_ms = []
        for mp_pt in self.milestone_particles:
            mp_pt['pos'] += mp_pt['vel']
            mp_pt['life'] -= 0.035
            if mp_pt['life'] > 0: updated_ms.append(mp_pt)
        self.milestone_particles = updated_ms

        updated_proj = []
        for proj in self.projectiles:
            proj['pos'] += proj['vel']
            if 0 <= proj['pos'][0] <= self.width and 0 <= proj['pos'][1] <= self.height:
                updated_proj.append(proj)
        self.projectiles = updated_proj

        hit_proj_indices = set()
        updated_targets = []

        for target in self.targets:
            target['pos'][1] += target['speed']
            target['rot'] += 0.05
            hit = False

            for idx, proj in enumerate(self.projectiles):
                if idx in hit_proj_indices: continue
                dist_sq = np.sum((target['pos'] - proj['pos'])**2)
                if dist_sq < (target['size'] + 12)**2:
                    hit = True
                    hit_proj_indices.add(idx)
                    break

            if hit:
                self.score += 10
                if self.score >= (self.milestone_tracker + 1) * 1000:
                    self.milestone_tracker += 1
                    self.trigger_milestone_scatter()

                self.create_shatter_effect(target['pos'], target['color'])
                continue

            if target['pos'][1] >= self.height - 15:
                self.lives -= 1
                self.minus_one_timer = 20
                self.warning_timer = 20
                if self.lives <= 0:
                    self.game_over = True
                    if self.score > high_scores["laser"]["score"]:
                        self.is_new_high_score = True
                continue

            updated_targets.append(target)

        self.targets = updated_targets
        self.projectiles = [p for i, p in enumerate(self.projectiles) if i not in hit_proj_indices]

        updated_frag = []
        for frag in self.fragments:
            frag['vel'][1] += frag['gravity']
            frag['pos'] += frag['vel']
            frag['life'] -= 0.04
            if frag['life'] > 0 and frag['pos'][1] < self.height:
                updated_frag.append(frag)
        self.fragments = updated_frag


game_engine = LaserGameEngine()


# --- PARTICLE SCATTER ENGINE ---
class SteeringParticleSystem:
    def __init__(self, count=180, width=800, height=500):
        self.count = count
        self.width, self.height = width, height
        self.reset_particles()
        self.loop_t = 0.0

    def reset_particles(self):
        self.particles = []
        for _ in range(self.count):
            self.particles.append({
                'pos': np.array([float(random.randint(20, self.width-20)), float(random.randint(20, self.height-20))]),
                'vel': np.array([random.uniform(-1.5, 1.5), random.uniform(-1.5, 1.5)]),
                'size': random.randint(2, 4)
            })

    def spawn_particle_at(self, pos):
        if len(self.particles) < 300:
            self.particles.append({
                'pos': np.array([float(pos[0]), float(pos[1])]),
                'vel': np.array([random.uniform(-4, 4), random.uniform(-4, 4)]),
                'size': random.randint(3, 5)
            })

    def update(self, hand_attractors, hand_repellers, is_infinity_loop=False, is_tornado=False, center_pt=None):
        self.loop_t += 0.04
        center_x = center_pt[0] if center_pt is not None else self.width / 2.0
        center_y = center_pt[1] if center_pt is not None else self.height / 2.0

        for idx, p in enumerate(self.particles):
            force = np.array([0.0, 0.0])

            if is_infinity_loop:
                phase = self.loop_t + (idx / float(len(self.particles))) * math.pi * 2.0
                scale = 180.0
                denom = 1.0 + math.sin(phase)**2
                inf_x = center_x + (scale * math.cos(phase)) / denom
                inf_y = center_y + (scale * math.sin(phase) * math.cos(phase)) / denom

                target_vec = np.array([inf_x, inf_y])
                dir_vec = target_vec - p['pos']
                dist = np.linalg.norm(dir_vec)
                if dist > 2:
                    force += (dir_vec / dist) * min(dist * 0.8, 12.0)

            elif is_tornado:
                dir_vec = np.array([center_x, center_y]) - p['pos']
                dist = np.linalg.norm(dir_vec)
                if dist > 2:
                    unit_dir = dir_vec / dist
                    force += unit_dir * (220.0 / (dist + 15.0))
                    perp_vec = np.array([-unit_dir[1], unit_dir[0]])
                    force += perp_vec * (350.0 / (dist + 10.0))

            else:
                for att in hand_attractors:
                    dir_vec = att - p['pos']
                    dist = np.linalg.norm(dir_vec)
                    if 5 < dist < 450:
                        force += (dir_vec / dist) * (180.0 / (dist + 20.0))

                for rep in hand_repellers:
                    dir_vec = p['pos'] - rep
                    dist = np.linalg.norm(dir_vec)
                    if 1 < dist < 220:
                        force += (dir_vec / dist) * (380.0 / (dist + 10.0))

            p['vel'] += force * app_state['particle_speed']
            p['vel'] *= 0.93
            p['pos'] += p['vel']

            if p['pos'][0] <= 5 or p['pos'][0] >= self.width - 5:
                p['vel'][0] *= -0.8
                p['pos'][0] = np.clip(p['pos'][0], 5, self.width - 5)
            if p['pos'][1] <= 5 or p['pos'][1] >= self.height - 5:
                p['vel'][1] *= -0.8
                p['pos'][1] = np.clip(p['pos'][1], 5, self.height - 5)


steering_sys = SteeringParticleSystem(count=180)


def check_finger_straight(landmarks, tip_idx, pip_idx, mcp_idx, wrist_idx=0):
    try:
        wrist = np.array([landmarks[wrist_idx].x, landmarks[wrist_idx].y])
        mcp = np.array([landmarks[mcp_idx].x, landmarks[mcp_idx].y])
        pip = np.array([landmarks[pip_idx].x, landmarks[pip_idx].y])
        tip = np.array([landmarks[tip_idx].x, landmarks[tip_idx].y])
        return (np.linalg.norm(tip - wrist) > np.linalg.norm(pip - wrist)) and (np.linalg.norm(pip - wrist) > np.linalg.norm(mcp - wrist))
    except Exception:
        return False


def check_loose_fist_position(landmarks):
    try:
        wrist = np.array([landmarks[0].x, landmarks[0].y])
        curled_count = 0
        tips = [8, 12, 16, 20]
        mcps = [5, 9, 13, 17]

        for t_idx, m_idx in zip(tips, mcps):
            tip = np.array([landmarks[t_idx].x, landmarks[t_idx].y])
            mcp = np.array([landmarks[m_idx].x, landmarks[m_idx].y])
            if np.linalg.norm(tip - wrist) < np.linalg.norm(mcp - wrist) * 1.35:
                curled_count += 1
        return curled_count >= 3
    except Exception:
        return False


def get_extended_fingertips(landmarks, w, h):
    finger_joints = [(4, 3, 2), (8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]
    extended_tips = {}
    for tip_idx, pip_idx, mcp_idx in finger_joints:
        if check_finger_straight(landmarks, tip_idx, pip_idx, mcp_idx):
            extended_tips[tip_idx] = (int(landmarks[tip_idx].x * w), int(landmarks[tip_idx].y * h))
    return extended_tips


def draw_curved_bar(overlay, pt1, pt2, color, thickness=10):
    p1, p2 = np.array(pt1, dtype=float), np.array(pt2, dtype=float)
    mid = (p1 + p2) / 2.0
    dir_vec = p2 - p1
    perp_vec = np.array([-dir_vec[1], dir_vec[0]])
    norm = np.linalg.norm(perp_vec)
    if norm > 0: perp_vec = (perp_vec / norm) * min(50.0, norm * 0.3)
    control_pt = mid + perp_vec

    curve_pts = []
    for t in np.linspace(0, 1, 15):
        pt = ((1 - t) ** 2) * p1 + 2 * (1 - t) * t * control_pt + (t ** 2) * p2
        curve_pts.append(safe_int_pt(pt))

    for i in range(len(curve_pts) - 1):
        cv2.line(overlay, curve_pts[i], curve_pts[i+1], color, thickness, cv2.LINE_AA)


def detect_custom_gestures(landmarks):
    try:
        thumb_ext = abs(landmarks[4].x - landmarks[2].x) > 0.05
        index_ext = landmarks[8].y < landmarks[6].y
        middle_ext = landmarks[12].y < landmarks[10].y
        ring_ext = landmarks[16].y < landmarks[14].y
        pinky_ext = landmarks[20].y < landmarks[18].y

        if index_ext and middle_ext and ring_ext and pinky_ext and not thumb_ext: return "Count: 4"
        if index_ext and middle_ext and ring_ext and not pinky_ext and not thumb_ext: return "Count: 3"
        if index_ext and middle_ext and not ring_ext and not pinky_ext and not thumb_ext:
            tip_dist = np.linalg.norm(np.array([landmarks[8].x, landmarks[8].y]) - np.array([landmarks[12].x, landmarks[12].y]))
            return "Victory" if tip_dist > 0.06 else "Count: 2"
        if index_ext and not middle_ext and not ring_ext and not pinky_ext and not thumb_ext: return "Count: 1"

        if middle_ext and not index_ext and not ring_ext and not pinky_ext: return "Fuck You"
        if pinky_ext and not index_ext and not middle_ext and not ring_ext: return "Nature's Call"
        if index_ext and not ring_ext and not pinky_ext: return "Pistol"
        if index_ext and pinky_ext and not middle_ext and not ring_ext: return "Swag"
    except Exception:
        pass
    return None


def get_rotation_matrices(angle_x, angle_y, angle_z=0.0):
    Rx = np.array([[1, 0, 0], [0, math.cos(angle_x), -math.sin(angle_x)], [0, math.sin(angle_x), math.cos(angle_x)]])
    Ry = np.array([[math.cos(angle_y), 0, math.sin(angle_y)], [0, 1, 0], [-math.sin(angle_y), 0, math.cos(angle_y)]])
    Rz = np.array([[math.cos(angle_z), -math.sin(angle_z), 0], [math.sin(angle_z), math.cos(angle_z), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def generate_buckyball_mesh(scale, center, rot_matrix):
    phi = (1 + math.sqrt(5)) / 2
    raw_verts = []
    for s1 in [-1, 1]:
        for s2 in [-1, 1]:
            raw_verts.extend([(0, s1*1, s2*3*phi), (s1*1, s2*3*phi, 0), (s2*3*phi, 0, s1*1)])

    for s1 in [-1, 1]:
        for s2 in [-1, 1]:
            for s3 in [-1, 1]:
                raw_verts.extend([(s1*1, s2*(2+phi), s3*2*phi), (s2*(2+phi), s3*2*phi, s1*1), (s3*(2+phi), s1*1, s2*2)])

    for s1 in [-1, 1]:
        for s2 in [-1, 1]:
            for s3 in [-1, 1]:
                raw_verts.extend([(s1*phi, s2*2, s3*(2*phi+1)), (s2*2, s3*(2*phi+1), s1*phi), (s3*(2+phi), s1*phi, s2*2)])

    unique_verts = []
    for v in raw_verts:
        if not any(np.allclose(v, uv, atol=1e-3) for uv in unique_verts): unique_verts.append(v)

    verts = np.array(unique_verts[:60])
    norms = np.linalg.norm(verts, axis=1)
    verts = verts / norms[:, np.newaxis] * max(15, scale)

    rotated = verts @ rot_matrix.T
    nodes = [safe_int_pt((center[0] + pt[0], center[1] + pt[1])) for pt in rotated]

    edges, faces = [], []
    num_nodes = len(nodes)
    edge_thresh = max(15, scale) * 0.75

    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if np.linalg.norm(rotated[i] - rotated[j]) < edge_thresh: edges.append((i, j))

    for i in range(0, num_nodes - 4, 5): faces.append([i, i+1, i+2, i+3, i+4])
    return nodes, edges, faces


def get_3d_shape_mesh(shape_name, center1, center2=None, is_single_hand=False, single_hand_pinch_scale=100, rot_angles=(0.0, 0.0, 0.0)):
    rot_matrix = get_rotation_matrices(*rot_angles)

    if is_single_hand:
        mid = np.array(center1)
        radius = max(20, single_hand_pinch_scale)
    else:
        c1, c2 = np.array(center1), np.array(center2)
        mid = (c1 + c2) / 2.0
        dist = np.linalg.norm(c2 - c1)
        if dist < 30 or dist > 700: return [], [], [], 0
        radius = dist / 2.0

    if shape_name in custom_cad_models:
        verts, faces = custom_cad_models[shape_name]
        if len(verts) > 0:
            scaled_verts = verts * radius
            rotated = scaled_verts @ rot_matrix.T
            nodes = [safe_int_pt((mid[0] + pt[0], mid[1] + pt[1])) for pt in rotated]
            edges = []
            for face in faces:
                for f_idx in range(len(face)):
                    e = (face[f_idx], face[(f_idx + 1) % len(face)])
                    if e not in edges and (e[1], e[0]) not in edges: edges.append(e)
            return nodes, edges, faces, radius

    if shape_name == 'buckyball':
        nodes, edges, faces = generate_buckyball_mesh(radius, mid, rot_matrix)
        return nodes, edges, faces, radius

    nodes, edges, faces = [], [], []

    if shape_name in ['cube', 'cuboid', 'trapezium']:
        s_top, s_bot = (1.0, 1.0) if shape_name == 'cube' else ((0.6, 0.6) if shape_name == 'cuboid' else (0.5, 1.0))
        r1, r2 = radius * s_top, radius * s_bot

        raw_nodes = np.array([
            [-r1, -r1, -r1], [r1, -r1, -r1], [r1, r1, -r1], [-r1, r1, -r1],
            [-r2, -r2, r2],  [r2, -r2, r2],  [r2, r2, r2],  [-r2, r2, r2]
        ])
        rotated = raw_nodes @ rot_matrix.T
        nodes = [safe_int_pt((mid[0] + pt[0], mid[1] + pt[1])) for pt in rotated]
        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        faces = [[0,1,2,3], [4,5,6,7], [0,1,5,4], [2,3,7,6], [0,3,7,4], [1,2,6,5]]

    elif shape_name == 'pyramid':
        raw_nodes = np.array([[0, -radius, 0], [-radius, radius, -radius], [radius, radius, -radius], [radius, radius, radius], [-radius, radius, radius]])
        rotated = raw_nodes @ rot_matrix.T
        nodes = [safe_int_pt((mid[0] + pt[0], mid[1] + pt[1])) for pt in rotated]
        edges = [(1,2),(2,3),(3,4),(4,1),(0,1),(0,2),(0,3),(0,4)]
        faces = [[1,2,3,4], [0,1,2], [0,2,3], [0,3,4]]

    # OCTAHEDRON / DOUBLE PYRAMID (REPLACED FOOTBALL)
    elif shape_name == 'octahedron':
        r = radius
        raw_nodes = np.array([[0, -r, 0], [0, r, 0], [r, 0, 0], [-r, 0, 0], [0, 0, r], [0, 0, -r]])
        rotated = raw_nodes @ rot_matrix.T
        nodes = [safe_int_pt((mid[0] + pt[0], mid[1] + pt[1])) for pt in rotated]
        edges = [(0,2),(0,3),(0,4),(0,5),(1,2),(1,3),(1,4),(1,5),(2,4),(4,3),(3,5),(5,2)]
        faces = [[0,2,4], [0,4,3], [0,3,5], [0,5,2], [1,2,4], [1,4,3], [1,3,5], [1,5,2]]

    elif shape_name == 'stellar':
        r = radius * 0.8
        raw_nodes = np.array([
            [0, r, 0], [0, -r, 0], [r, 0, 0], [-r, 0, 0], [0, 0, r], [0, 0, -r],
            [r*0.5, r*0.5, r*0.5], [-r*0.5, r*0.5, r*0.5], [r*0.5, -r*0.5, r*0.5], [-r*0.5, -r*0.5, r*0.5]
        ])
        rotated = raw_nodes @ rot_matrix.T
        nodes = [safe_int_pt((mid[0] + pt[0], mid[1] + pt[1])) for pt in rotated]
        edges = [(0,2),(0,3),(0,4),(0,5),(1,2),(1,3),(1,4),(1,5),(2,4),(4,3),(3,5),(5,2),(6,7),(7,9),(9,8),(8,6)]
        faces = [[0,2,4], [0,4,3], [0,3,5], [0,5,2], [1,2,4], [1,4,3], [1,3,5], [1,5,2]]

    # FIXED BRILLIANT DIAMOND GEM GEOMETRY
    elif shape_name == 'gem':
        r = radius
        raw_nodes = np.array([
            [0, -r * 0.9, 0],  # Bottom Pavilion Point (0)
            [r * 0.6, -r * 0.2, 0], [0, -r * 0.2, r * 0.6], [-r * 0.6, -r * 0.2, 0], [0, -r * 0.2, -r * 0.6], # Middle Girdle Ring (1..4)
            [r * 0.4, r * 0.7, 0], [0, r * 0.7, r * 0.4], [-r * 0.4, r * 0.7, 0], [0, r * 0.7, -r * 0.4]    # Top Flat Crown Ring (5..8)
        ])
        rotated = raw_nodes @ rot_matrix.T
        nodes = [safe_int_pt((mid[0] + pt[0], mid[1] + pt[1])) for pt in rotated]
        edges = [
            (0,1),(0,2),(0,3),(0,4),             # Bottom cone ribs
            (1,2),(2,3),(3,4),(4,1),             # Girdle ring
            (1,5),(2,6),(3,7),(4,8),             # Pavilion to crown ribs
            (5,6),(6,7),(7,8),(8,5)              # Crown top ring
        ]
        faces = [[0,1,2], [0,2,3], [0,3,4], [0,4,1], [1,2,6,5], [2,3,7,6], [3,4,8,7], [4,1,5,8], [5,6,7,8]]

    elif shape_name == 'torus':
        raw_nodes = []
        edges = []
        R, r_torus = radius * 0.75, radius * 0.35
        steps = 8
        for i in range(steps):
            u = (i / steps) * 2 * math.pi
            for j in range(steps):
                v = (j / steps) * 2 * math.pi
                x = (R + r_torus * math.cos(v)) * math.cos(u)
                y = (R + r_torus * math.cos(v)) * math.sin(u)
                z = r_torus * math.sin(v)
                raw_nodes.append([x, y, z])
                
                curr = i * steps + j
                next_u = ((i + 1) % steps) * steps + j
                next_v = i * steps + ((j + 1) % steps)
                edges.append((curr, next_u))
                edges.append((curr, next_v))

        rotated = np.array(raw_nodes) @ rot_matrix.T
        nodes = [safe_int_pt((mid[0] + pt[0], mid[1] + pt[1])) for pt in rotated]
        faces = []
        return nodes, edges, faces, radius

    return nodes, edges, faces, radius


def draw_single_shape(overlay, nodes, edges, faces, fill_color):
    for face in faces:
        if nodes and all(0 <= idx < len(nodes) for idx in face):
            pts = np.array([nodes[idx] for idx in face], np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(overlay, [pts], fill_color)

    for e in edges:
        if nodes and 0 <= e[0] < len(nodes) and 0 <= e[1] < len(nodes):
            cv2.line(overlay, nodes[e[0]], nodes[e[1]], (255, 255, 255), 1, cv2.LINE_AA)

    for pt in nodes:
        cv2.circle(overlay, pt, 4, (0, 255, 255), -1)


# --- TOP-VIEW SPORTS CAR RENDERER ---
def draw_top_view_sports_car(overlay, cx, cy, steering_angle):
    rad_tilt = math.radians(steering_angle * 0.35)
    cos_a, sin_a = math.cos(rad_tilt), math.sin(rad_tilt)

    def rot_pt(px, py):
        rx = px * cos_a - py * sin_a
        ry = px * sin_a + py * cos_a
        return safe_int_pt((cx + rx, cy + ry))

    hl_l = rot_pt(-22, -45)
    hl_r = rot_pt(22, -45)
    beam_l = [hl_l, rot_pt(-40, -180), rot_pt(-5, -180)]
    beam_r = [hl_r, rot_pt(5, -180), rot_pt(40, -180)]
    cv2.fillPoly(overlay, [np.array(beam_l, np.int32)], (0, 255, 255))
    cv2.fillPoly(overlay, [np.array(beam_r, np.int32)], (0, 255, 255))

    tire_w, tire_h = 10, 22
    tires_pos = [(-28, -28), (28, -28), (-29, 22), (29, 22)]
    for tx, ty in tires_pos:
        pt = rot_pt(tx, ty)
        cv2.rectangle(overlay, (pt[0] - tire_w//2, pt[1] - tire_h//2), (pt[0] + tire_w//2, pt[1] + tire_h//2), (20, 20, 20), -1)
        cv2.rectangle(overlay, (pt[0] - tire_w//2, pt[1] - tire_h//2), (pt[0] + tire_w//2, pt[1] + tire_h//2), (0, 255, 255), 1)

    car_body_raw = [
        (0, -50), (18, -38), (24, -10), (26, 25), (18, 42),
        (-18, 42), (-26, 25), (-24, -10), (-18, -38)
    ]
    car_body_pts = np.array([rot_pt(x, y) for x, y in car_body_raw], np.int32)
    cv2.fillPoly(overlay, [car_body_pts], (220, 30, 30))
    cv2.polylines(overlay, [car_body_pts], True, (255, 255, 255), 2)

    stripe_l = [rot_pt(-6, -42), rot_pt(-2, -42), rot_pt(-2, 0), rot_pt(-6, 0)]
    stripe_r = [rot_pt(2, -42), rot_pt(6, -42), rot_pt(6, 0), rot_pt(2, 0)]
    cv2.fillPoly(overlay, [np.array(stripe_l, np.int32)], (240, 240, 240))
    cv2.fillPoly(overlay, [np.array(stripe_r, np.int32)], (240, 240, 240))

    windshield = [rot_pt(-14, -20), rot_pt(14, -20), rot_pt(12, 0), rot_pt(-12, 0)]
    rear_glass = [rot_pt(-12, 10), rot_pt(12, 10), rot_pt(10, 25), rot_pt(-10, 25)]
    cv2.fillPoly(overlay, [np.array(windshield, np.int32)], (0, 230, 255))
    cv2.fillPoly(overlay, [np.array(rear_glass, np.int32)], (0, 230, 255))

    cv2.circle(overlay, rot_pt(-26, -18), 4, (0, 255, 255), -1)
    cv2.circle(overlay, rot_pt(26, -18), 4, (0, 255, 255), -1)
    cv2.circle(overlay, rot_pt(-16, 40), 4, (0, 0, 255), -1)
    cv2.circle(overlay, rot_pt(16, 40), 4, (0, 0, 255), -1)


# --- DASHBOARD CLUSTER ---
def draw_dashboard_hud(overlay, speed_kmh, distance_m, lives, score, minus_one_timer=0):
    cx, cy, r = 320, 52, 42
    cv2.circle(overlay, (cx, cy), r, (15, 18, 24), -1)
    cv2.circle(overlay, (cx, cy), r, (0, 255, 255), 2)
    cv2.circle(overlay, (cx, cy), r - 6, (40, 45, 55), 1)

    for ang_deg in range(135, 405, 30):
        rad = math.radians(ang_deg)
        x1 = int(cx + (r - 10) * math.cos(rad))
        y1 = int(cy + (r - 10) * math.sin(rad))
        x2 = int(cx + (r - 3) * math.cos(rad))
        y2 = int(cy + (r - 3) * math.sin(rad))
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 255), 1)

    needle_val = min(max(0.0, speed_kmh), 180.0)
    needle_angle = 135.0 + (needle_val / 180.0) * 270.0
    needle_rad = math.radians(needle_angle)
    nx = int(cx + (r - 8) * math.cos(needle_rad))
    ny = int(cy + (r - 8) * math.sin(needle_rad))
    cv2.line(overlay, (cx, cy), (nx, ny), (50, 50, 255), 3, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), 5, (255, 255, 255), -1)

    cv2.rectangle(overlay, (370, 10), (530, 92), (15, 18, 24), -1)
    cv2.rectangle(overlay, (370, 10), (530, 92), (0, 255, 255), 2)

    cv2.putText(overlay, f"{int(speed_kmh)}", (380, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.putText(overlay, "KM/H", (445, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    dist_km = distance_m / 1000.0
    cv2.putText(overlay, f"DIST: {dist_km:05.2f} KM", (380, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 120), 2)

    hs_name = high_scores["drive"]["name"]
    hs_val = high_scores["drive"]["score"]
    cv2.rectangle(overlay, (20, 85), (250, 115), (15, 18, 24), -1)
    cv2.rectangle(overlay, (20, 85), (250, 115), (0, 255, 255), 1)
    cv2.putText(overlay, f"BEST: {hs_name} - {hs_val}", (28, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    cv2.putText(overlay, f"SCORE: {score}", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)
    cv2.putText(overlay, f"LIVES: {lives}", (800 - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    if minus_one_timer > 0:
        cv2.putText(overlay, "-1", (800 - 130, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 50, 255), 3)


def generate_frames():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 400)

    frame_counter = 0

    with vision.GestureRecognizer.create_from_options(options) as recognizer:
        while True:
            if not app_state['camera_on']:
                blank_frame = np.zeros((500, 800, 3), dtype=np.uint8)
                cv2.putText(blank_frame, "Camera Suspended", (280, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 100), 2, cv2.LINE_AA)
                ret, buffer = cv2.imencode('.jpg', blank_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                time.sleep(0.1)
                continue

            success, frame = cap.read()
            if not success: break

            frame_counter += 1
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (800, 500))
            h, w, _ = frame.shape

            if frame_counter % 2 == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                frame_timestamp_ms = int(time.time() * 1000)
                recognizer.recognize_async(mp_image, frame_timestamp_ms)

            current_res = None
            with result_lock:
                current_res = latest_result

            if current_res is not None and current_res.hand_landmarks:
                try:
                    num_hands = len(current_res.hand_landmarks)

                    for hand_landmarks in current_res.hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style()
                        )

                    fill_color = COLOR_PALETTE.get(app_state['active_color'], (0, 255, 120))

                    # --- MODE 1: DRIVE MODE ---
                    if app_state['current_mode'] == 'drive':
                        overlay = frame.copy()
                        steering_angle = 0.0
                        wheel_center = (w // 2, h - 110)

                        if num_hands == 2:
                            h1 = current_res.hand_landmarks[0]
                            h2 = current_res.hand_landmarks[1]
                            p1 = np.array([h1[0].x * w, h1[0].y * h])
                            p2 = np.array([h2[0].x * w, h2[0].y * h])

                            left_p = p1 if p1[0] < p2[0] else p2
                            right_p = p2 if p1[0] < p2[0] else p1

                            delta = right_p - left_p
                            steering_angle = math.degrees(math.atan2(delta[1], delta[0]))
                            wheel_center = safe_int_pt(((left_p[0] + right_p[0]) / 2, (left_p[1] + right_p[1]) / 2))

                        elif num_hands == 1:
                            hand = current_res.hand_landmarks[0]
                            wrist = np.array([hand[0].x * w, hand[0].y * h])
                            mcp = np.array([hand[9].x * w, hand[9].y * h])
                            vec = mcp - wrist
                            angle_rad = math.atan2(vec[1], vec[0]) + (math.pi / 2.0)
                            steering_angle = math.degrees(angle_rad)
                            wheel_center = safe_int_pt(wrist)

                        drive_engine.update(steering_angle)

                        is_night = ((drive_engine.score // 500) % 2 == 1)

                        sky_color = (15, 10, 20) if is_night else (45, 25, 15)
                        cv2.rectangle(overlay, (0, 0), (w, 180), sky_color, -1)

                        if is_night:
                            moon_c = (w - 160, 65)
                            cv2.circle(overlay, moon_c, 38, (240, 240, 240), -1)
                            cv2.circle(overlay, (moon_c[0] - 12, moon_c[1] - 8), 34, sky_color, -1)
                            for sx, sy in [(80, 40), (220, 25), (480, 35), (600, 50)]:
                                cv2.circle(overlay, (sx, sy), 2, (255, 255, 255), -1)
                        else:
                            sun_center = (w - 160, 65)
                            cv2.circle(overlay, sun_center, 40, (0, 220, 255), -1)
                            cv2.circle(overlay, sun_center, 52, (0, 160, 255), 3)

                        road_top_left = (int(w * 0.38), 180)
                        road_top_right = (int(w * 0.62), 180)
                        road_bot_left = (int(w * 0.05), h)
                        road_bot_right = (int(w * 0.95), h)

                        road_poly = np.array([road_top_left, road_top_right, road_bot_right, road_bot_left], np.int32)
                        cv2.fillPoly(overlay, [road_poly], (20, 20, 25) if is_night else (30, 30, 35))
                        cv2.polylines(overlay, [road_poly], True, (0, 255, 255), 3)

                        for i in range(7):
                            t = ((i * 40 + drive_engine.road_offset) % 280) / 280.0
                            y_line = int(180 + t * (h - 180))
                            x_center = int(w * 0.5)
                            dash_w = int(2 + t * 12)
                            cv2.line(overlay, (x_center, y_line), (x_center, y_line + int(10 * t + 2)), (255, 255, 255), dash_w)

                        for obs in drive_engine.obstacles:
                            ox, oy = int(obs['pos'][0]), int(obs['pos'][1])
                            ow, oh = int(55 * obs['scale']), int(45 * obs['scale'])
                            pts = np.array([[ox - ow, oy - oh], [ox + ow, oy - oh], [ox + ow, oy + oh], [ox - ow, oy + oh]], np.int32)
                            cv2.fillPoly(overlay, [pts], obs['color'])
                            cv2.polylines(overlay, [pts], True, (255, 255, 255), 2)

                        cx_car, cy_car = int(drive_engine.car_x), h - 65
                        for ep in drive_engine.exhaust_particles:
                            cv2.circle(overlay, safe_int_pt(ep['pos']), ep['size'], (0, 150, 255), -1)

                        draw_top_view_sports_car(overlay, cx_car, cy_car, steering_angle)

                        for p in drive_engine.crash_particles:
                            cv2.circle(overlay, safe_int_pt(p['pos']), p['size'], p['color'], -1)

                        for mp_pt in drive_engine.milestone_particles:
                            cv2.circle(overlay, safe_int_pt(mp_pt['pos']), mp_pt['size'], mp_pt['color'], -1)

                        if (drive_engine.score % 1000 < 120) and (drive_engine.score >= 1000):
                            if (int(time.time() * 6) % 2 == 0):
                                cv2.putText(overlay, "1000+", (w//2 - 110, 260), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 255, 255), 5)

                        if drive_engine.flash_timer > 0:
                            drive_engine.flash_timer -= 1
                            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), 6)

                        rad_ang = math.radians(steering_angle)
                        wheel_r = 50
                        cv2.circle(overlay, wheel_center, wheel_r, (0, 255, 255), 3)
                        cv2.circle(overlay, wheel_center, 12, (0, 150, 255), -1)
                        spoke1_x = int(wheel_center[0] + wheel_r * math.cos(rad_ang))
                        spoke1_y = int(wheel_center[1] + wheel_r * math.sin(rad_ang))
                        spoke2_x = int(wheel_center[0] - wheel_r * math.cos(rad_ang))
                        spoke2_y = int(wheel_center[1] - wheel_r * math.sin(rad_ang))
                        cv2.line(overlay, wheel_center, (spoke1_x, spoke1_y), (0, 255, 255), 4)
                        cv2.line(overlay, wheel_center, (spoke2_x, spoke2_y), (0, 255, 255), 4)

                        if drive_engine.minus_one_timer > 0:
                            drive_engine.minus_one_timer -= 1

                        draw_dashboard_hud(overlay, drive_engine.speed_kmh, drive_engine.distance_m, drive_engine.lives, drive_engine.score, drive_engine.minus_one_timer)

                        if drive_engine.game_over:
                            cv2.rectangle(overlay, (160, 140), (640, 360), (0, 0, 0), -1)
                            cv2.rectangle(overlay, (160, 140), (640, 360), (50, 50, 255), 3)
                            cv2.putText(overlay, "CRASH! GAME OVER", (240, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 50, 255), 3)
                            
                            if drive_engine.is_new_high_score:
                                cv2.putText(overlay, "🏆 NEW HIGH SCORE! 🏆", (230, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                                p_name = drive_engine.player_name if drive_engine.player_name else "Enter Name in UI"
                                cv2.putText(overlay, f"RECORD: {p_name} - {drive_engine.score}", (210, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 120), 2)
                            else:
                                cv2.putText(overlay, f"TOTAL DISTANCE: {drive_engine.distance_m/1000.0:.2f} KM", (230, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                                cv2.putText(overlay, f"FINAL SCORE: {drive_engine.score}", (280, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)

                            cv2.putText(overlay, "Press Spacebar to Restart", (260, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

                        cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

                    # --- MODE 2: LASER SHOOTER MODE ---
                    elif app_state['current_mode'] == 'game' and num_hands > 0:
                        overlay = frame.copy()
                        is_night = ((game_engine.score // 500) % 2 == 1)

                        if is_night:
                            cv2.rectangle(overlay, (0, 0), (w, h), (10, 10, 15), -1)

                        hand = current_res.hand_landmarks[0]
                        wrist = np.array([hand[0].x * w, hand[0].y * h])
                        mcp = np.array([hand[9].x * w, hand[9].y * h])
                        index_tip = np.array([hand[8].x * w, hand[8].y * h])

                        aim_dir = index_tip - wrist
                        norm_val = np.linalg.norm(aim_dir)
                        if norm_val < 1e-4: aim_dir = np.array([0.0, -1.0])

                        cv2.circle(overlay, safe_int_pt(wrist), 42, (0, 255, 255), 2)
                        cv2.circle(overlay, safe_int_pt(wrist), 32, (255, 0, 150), 3)
                        cv2.circle(overlay, safe_int_pt(wrist), 18, (0, 255, 255), -1)

                        cv2.line(overlay, safe_int_pt(wrist), safe_int_pt(mcp), (0, 255, 255), 3)
                        cv2.circle(overlay, safe_int_pt(mcp), 10, (255, 255, 0), 2)

                        laser_end = wrist + (aim_dir / (np.linalg.norm(aim_dir) + 1e-5)) * 800.0
                        cv2.line(overlay, safe_int_pt(wrist), safe_int_pt(laser_end), (0, 0, 255), 2, cv2.LINE_AA)
                        cv2.circle(overlay, safe_int_pt(laser_end), 8, (0, 255, 255), 2)

                        is_firing = check_loose_fist_position(hand)
                        if not is_firing and (current_res.gestures and len(current_res.gestures) > 0 and len(current_res.gestures[0]) > 0):
                            if current_res.gestures[0][0].category_name in ["Closed_Fist", "Pistol"]:
                                is_firing = True

                        if is_firing:
                            game_engine.fire_laser(wrist, aim_dir)
                            cv2.circle(overlay, safe_int_pt(wrist), 65, (0, 255, 255), 4)

                        game_engine.update()

                        for proj in game_engine.projectiles:
                            cv2.circle(overlay, safe_int_pt(proj['pos']), 7, (0, 255, 255), -1)
                            cv2.circle(overlay, safe_int_pt(proj['pos']), 13, (0, 150, 255), 2)

                        for target in game_engine.targets:
                            tx, ty = int(target['pos'][0]), int(target['pos'][1])
                            tsize = target['size']
                            pts = np.array([[tx - tsize, ty - tsize], [tx + tsize, ty - tsize], [tx + tsize, ty + tsize], [tx - tsize, ty + tsize]], np.int32)
                            cv2.fillPoly(overlay, [pts], target['color'])
                            cv2.polylines(overlay, [pts], True, (255, 255, 255), 2)

                        for frag in game_engine.fragments:
                            cv2.circle(overlay, safe_int_pt(frag['pos']), frag['size'], frag['color'], -1)

                        for mp_pt in game_engine.milestone_particles:
                            cv2.circle(overlay, safe_int_pt(mp_pt['pos']), mp_pt['size'], mp_pt['color'], -1)

                        if (game_engine.score % 1000 < 120) and (game_engine.score >= 1000):
                            if (int(time.time() * 6) % 2 == 0):
                                cv2.putText(overlay, "1000+", (w//2 - 110, 260), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 255, 255), 5)

                        cv2.putText(overlay, f"SCORE: {game_engine.score}", (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
                        cv2.putText(overlay, f"LIVES: {game_engine.lives}", (w - 220, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                        if game_engine.minus_one_timer > 0:
                            game_engine.minus_one_timer -= 1
                            cv2.putText(overlay, "-1", (w - 140, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 50, 255), 3)

                        hs_name = high_scores["laser"]["name"]
                        hs_val = high_scores["laser"]["score"]
                        cv2.rectangle(overlay, (25, 60), (250, 90), (15, 18, 24), -1)
                        cv2.rectangle(overlay, (25, 60), (250, 90), (0, 255, 255), 1)
                        cv2.putText(overlay, f"BEST: {hs_name} - {hs_val}", (32, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

                        if game_engine.warning_timer > 0:
                            game_engine.warning_timer -= 1
                            cv2.putText(overlay, "WARNING: TARGET BREACH!", (w//2 - 180, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 255), 3)

                        if game_engine.game_over:
                            cv2.rectangle(overlay, (150, 140), (650, 360), (0, 0, 0), -1)
                            cv2.rectangle(overlay, (150, 140), (650, 360), (50, 50, 255), 3)
                            cv2.putText(overlay, "ARMOR CRITICAL - GAME OVER", (170, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 255), 2)

                            if game_engine.is_new_high_score:
                                cv2.putText(overlay, "🏆 NEW HIGH SCORE! 🏆", (230, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                                p_name = game_engine.player_name if game_engine.player_name else "Enter Name in UI"
                                cv2.putText(overlay, f"RECORD: {p_name} - {game_engine.score}", (210, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 120), 2)
                            else:
                                cv2.putText(overlay, f"FINAL SCORE: {game_engine.score}", (280, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

                            cv2.putText(overlay, "Press Spacebar to Restart", (250, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

                        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

                    # --- MODE 3: MID-AIR 3D DRAWING ---
                    elif app_state['current_mode'] == 'drawing' and num_hands > 0:
                        overlay = frame.copy()
                        hand = current_res.hand_landmarks[0]
                        index_tip = (int(hand[8].x * w), int(hand[8].y * h))

                        if check_finger_straight(hand, 8, 6, 5):
                            if not drawn_3d_points or np.linalg.norm(np.array(drawn_3d_points[-1]) - np.array(index_tip)) > 5:
                                drawn_3d_points.append(index_tip)

                        for path, col in drawn_3d_paths:
                            for i in range(len(path) - 1):
                                cv2.line(overlay, path[i], path[i+1], col, 4, cv2.LINE_AA)

                        for i in range(len(drawn_3d_points) - 1):
                            cv2.line(overlay, drawn_3d_points[i], drawn_3d_points[i+1], fill_color, 4, cv2.LINE_AA)
                            cv2.circle(overlay, drawn_3d_points[i], 3, (0, 255, 255), -1)

                        cv2.circle(overlay, index_tip, 8, (0, 255, 0), -1)
                        cv2.addWeighted(overlay, 0.60, frame, 0.40, 0, frame)

                    # --- MODE 4: PARTICLE SCATTER ---
                    elif app_state['current_mode'] == 'steering' and num_hands > 0:
                        overlay = frame.copy()
                        hand_attractors, hand_repellers = [], []
                        open_palms, closed_fists = [], []

                        for idx, hand_landmarks in enumerate(current_res.hand_landmarks):
                            palm_center = np.array([hand_landmarks[9].x * w, hand_landmarks[9].y * h])
                            top_g = "Unknown"
                            if (current_res.gestures and len(current_res.gestures) > idx and len(current_res.gestures[idx]) > 0):
                                top_g = current_res.gestures[idx][0].category_name

                            is_fist = check_loose_fist_position(hand_landmarks) or (top_g == "Closed_Fist")

                            if is_fist:
                                closed_fists.append(palm_center)
                                hand_repellers.append(palm_center)
                            else:
                                open_palms.append(palm_center)
                                hand_attractors.append(palm_center)

                        is_inf_loop = (len(open_palms) >= 2)
                        is_tornado_mode = (len(closed_fists) >= 2)
                        center_pt = np.mean(open_palms + closed_fists, axis=0) if (open_palms or closed_fists) else None

                        steering_sys.update(hand_attractors, hand_repellers, is_infinity_loop=is_inf_loop, is_tornado=is_tornado_mode, center_pt=center_pt)

                        for p in steering_sys.particles:
                            px, py = int(p['pos'][0]), int(p['pos'][1])
                            speed = np.linalg.norm(p['vel'])
                            if speed > 2.0:
                                prev_p = (int(px - p['vel'][0]*2), int(py - p['vel'][1]*2))
                                cv2.line(overlay, prev_p, (px, py), fill_color, 1, cv2.LINE_AA)
                            cv2.circle(overlay, (px, py), p['size'], fill_color, -1)

                        cv2.addWeighted(overlay, 0.60, frame, 0.40, 0, frame)

                    # --- MODE 5: 3D FIGURE & CAD ---
                    elif app_state['current_mode'] == '3d_figure' and num_hands > 0:
                        overlay = frame.copy()

                        if app_state['combine_hands']:
                            is_fist = check_loose_fist_position(current_res.hand_landmarks[0])

                            if num_hands == 1:
                                hand = current_res.hand_landmarks[0]
                                wrist = np.array([hand[0].x * w, hand[0].y * h])
                                index_mcp = np.array([hand[5].x * w, hand[5].y * h])
                                thumb_tip = np.array([hand[4].x * w, hand[4].y * h])
                                index_tip = np.array([hand[8].x * w, hand[8].y * h])

                                vec = index_mcp - wrist
                                rot_z = math.atan2(vec[1], vec[0])
                                rot_x = ((index_tip[1] / h) - 0.5) * math.pi
                                rot_y = ((index_tip[0] / w) - 0.5) * math.pi

                                pinch_dist = float(np.linalg.norm(thumb_tip - index_tip))
                                scaled_radius = max(25, pinch_dist * 1.5)

                                nodes, edges, faces, r = get_3d_shape_mesh(
                                    app_state['left_shape'], 
                                    (int(index_tip[0]), int(index_tip[1])), 
                                    is_single_hand=True, 
                                    single_hand_pinch_scale=scaled_radius,
                                    rot_angles=(rot_x, rot_y, rot_z)
                                )
                            else:
                                h1, h2 = current_res.hand_landmarks[0], current_res.hand_landmarks[1]
                                p1, p2 = np.array([h1[8].x * w, h1[8].y * h]), np.array([h2[8].x * w, h2[8].y * h])

                                delta = p2 - p1
                                twist_angle = math.atan2(delta[1], delta[0])
                                pitch_angle = (((p1[1] + p2[1]) / 2.0 / h) - 0.5) * math.pi

                                nodes, edges, faces, r = get_3d_shape_mesh(
                                    app_state['left_shape'], 
                                    (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), 
                                    is_single_hand=False,
                                    rot_angles=(pitch_angle, twist_angle * 0.5, twist_angle)
                                )

                            if nodes:
                                if not shape_particle_sys.particles: shape_particle_sys.init_particles(nodes)
                                for i, p in enumerate(shape_particle_sys.particles):
                                    target_pt = nodes[i % len(nodes)]
                                    p['target'] = np.array([float(target_pt[0]), float(target_pt[1])])
                                shape_particle_sys.update(is_fist)

                            if is_fist:
                                for p in shape_particle_sys.particles:
                                    cv2.circle(overlay, safe_int_pt(p['pos']), p['size'], fill_color, -1)
                            else:
                                draw_single_shape(overlay, nodes, edges, faces, fill_color)

                        else:
                            hand_data = {}
                            for idx, hand_landmarks in enumerate(current_res.hand_landmarks):
                                raw_h = current_res.handedness[idx][0].category_name
                                real_h = "Right" if raw_h == "Left" else "Left"

                                wrist = np.array([hand_landmarks[0].x * w, hand_landmarks[0].y * h])
                                index_mcp = np.array([hand_landmarks[5].x * w, hand_landmarks[5].y * h])
                                thumb_tip = np.array([hand_landmarks[4].x * w, hand_landmarks[4].y * h])
                                index_tip = np.array([hand_landmarks[8].x * w, hand_landmarks[8].y * h])

                                vec = index_mcp - wrist
                                rot_z = math.atan2(vec[1], vec[0])
                                rot_x = ((index_tip[1] / h) - 0.5) * math.pi
                                rot_y = ((index_tip[0] / w) - 0.5) * math.pi

                                pinch_dist = float(np.linalg.norm(thumb_tip - index_tip))
                                scaled_radius = max(25, pinch_dist * 1.5)

                                shape_name = app_state['left_shape'] if real_h == 'Left' else app_state['right_shape']

                                nodes, edges, faces, radius = get_3d_shape_mesh(
                                    shape_name,
                                    (int(index_tip[0]), int(index_tip[1])),
                                    is_single_hand=True,
                                    single_hand_pinch_scale=scaled_radius,
                                    rot_angles=(rot_x, rot_y, rot_z)
                                )

                                hand_data[real_h] = {
                                    'center': index_tip, 'radius': radius,
                                    'nodes': nodes, 'edges': edges, 'faces': faces
                                }

                            is_colliding = False
                            if 'Left' in hand_data and 'Right' in hand_data:
                                dist_between = np.linalg.norm(hand_data['Left']['center'] - hand_data['Right']['center'])
                                thresh = hand_data['Left']['radius'] + hand_data['Right']['radius']
                                if dist_between < thresh: is_colliding = True

                            if is_colliding:
                                all_nodes = hand_data['Left']['nodes'] + hand_data['Right']['nodes']
                                if all_nodes:
                                    if not shape_particle_sys.particles or len(shape_particle_sys.particles) < 160:
                                        shape_particle_sys.init_particles(all_nodes)

                                    for i, p in enumerate(shape_particle_sys.particles):
                                        target_pt = all_nodes[i % len(all_nodes)]
                                        p['target'] = np.array([float(target_pt[0]), float(target_pt[1])])

                                    mid_pt = (hand_data['Left']['center'] + hand_data['Right']['center']) / 2.0
                                    shape_particle_sys.update(True, mid_pt)

                                    for p in shape_particle_sys.particles:
                                        cv2.circle(overlay, safe_int_pt(p['pos']), p['size'], (0, 255, 255), -1)
                            else:
                                for h_key in hand_data:
                                    h_obj = hand_data[h_key]
                                    draw_single_shape(overlay, h_obj['nodes'], h_obj['edges'], h_obj['faces'], fill_color)

                        cv2.addWeighted(overlay, 0.40, frame, 0.60, 0, frame)

                    # --- MODE 6: BARS ---
                    elif app_state['current_mode'] == 'bars' and num_hands >= 1:
                        overlay = frame.copy()
                        bar_color = COLOR_PALETTE.get(app_state['bar_color'], (255, 120, 0))

                        if num_hands == 2:
                            tips1 = get_extended_fingertips(current_res.hand_landmarks[0], w, h)
                            tips2 = get_extended_fingertips(current_res.hand_landmarks[1], w, h)

                            for tip_id in [4, 8, 12, 16, 20]:
                                if tip_id in tips1 and tip_id in tips2:
                                    pt1, pt2 = tips1[tip_id], tips2[tip_id]
                                    if app_state['bar_style'] == 'curvy':
                                        draw_curved_bar(overlay, pt1, pt2, bar_color, thickness=10)
                                    else:
                                        cv2.line(overlay, pt1, pt2, bar_color, 10, cv2.LINE_AA)

                                    cv2.circle(overlay, pt1, 8, (255, 255, 255), -1)
                                    cv2.circle(overlay, pt2, 8, (255, 255, 255), -1)

                        elif num_hands == 1:
                            tips = get_extended_fingertips(current_res.hand_landmarks[0], w, h)
                            active_tips = [tips[tid] for tid in [4, 8, 12, 16, 20] if tid in tips]

                            for i in range(len(active_tips) - 1):
                                pt1, pt2 = active_tips[i], active_tips[i+1]
                                if app_state['bar_style'] == 'curvy':
                                    draw_curved_bar(overlay, pt1, pt2, bar_color, thickness=8)
                                else:
                                    cv2.line(overlay, pt1, pt2, bar_color, 8, cv2.LINE_AA)

                                cv2.circle(overlay, pt1, 6, (255, 255, 255), -1)
                                cv2.circle(overlay, pt2, 6, (255, 255, 255), -1)

                        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

                except Exception:
                    pass

            ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    cap.release()


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/submit_high_score', methods=['POST'])
def submit_high_score():
    data = request.json
    mode = data.get('mode')
    name = data.get('name', 'Player').strip() or 'Player'

    if mode in high_scores:
        if mode == 'drive':
            high_scores['drive']['name'] = name
            high_scores['drive']['score'] = drive_engine.score
            drive_engine.player_name = name
        elif mode == 'laser':
            high_scores['laser']['name'] = name
            high_scores['laser']['score'] = game_engine.score
            game_engine.player_name = name

        save_high_scores()
        return jsonify({"status": "success", "high_scores": high_scores})
    return jsonify({"status": "error", "message": "Invalid game mode"})

@app.route('/api/restart_drive', methods=['POST'])
def restart_drive():
    drive_engine.reset_game()
    return jsonify({"status": "restarted"})

@app.route('/api/restart_game', methods=['POST'])
def restart_game():
    game_engine.reset_game()
    return jsonify({"status": "restarted"})

@app.route('/api/upload_obj', methods=['POST'])
def upload_obj():
    if 'file' not in request.files: return jsonify({"status": "error", "message": "No file uploaded"})
    file = request.files['file']
    if file.filename == '': return jsonify({"status": "error", "message": "Empty filename"})
    
    content = file.read()
    model_name = os.path.splitext(file.filename)[0]
    parsed_cad = parse_obj_file(content)
    if len(parsed_cad[0]) == 0: return jsonify({"status": "error", "message": "Invalid OBJ file"})

    custom_cad_models[model_name] = parsed_cad
    return jsonify({"status": "success", "model_name": model_name})

@app.route('/api/clear_drawing', methods=['POST'])
def clear_drawing():
    global drawn_3d_points, drawn_3d_paths
    drawn_3d_points = []
    drawn_3d_paths = []
    return jsonify({"status": "cleared"})

@app.route('/api/save_drawing', methods=['POST'])
def save_drawing():
    global drawn_3d_points, drawn_3d_paths
    if drawn_3d_points:
        fill_color = COLOR_PALETTE.get(app_state['active_color'], (0, 255, 120))
        drawn_3d_paths.append((list(drawn_3d_points), fill_color))
        drawn_3d_points = []
    return jsonify({"status": "saved"})

@app.route('/api/reset_particles', methods=['POST'])
def reset_particles():
    steering_sys.reset_particles()
    return jsonify({"status": "reset"})

@app.route('/api/state', methods=['GET', 'POST'])
def handle_state():
    if request.method == 'POST':
        data = request.json
        if 'camera_on' in data: app_state['camera_on'] = data['camera_on']
        if 'current_mode' in data: app_state['current_mode'] = data['current_mode']
        if 'left_shape' in data: app_state['left_shape'] = data['left_shape']
        if 'right_shape' in data: app_state['right_shape'] = data['right_shape']
        if 'combine_hands' in data: app_state['combine_hands'] = data['combine_hands']
        if 'active_color' in data: app_state['active_color'] = data['active_color']
        if 'bar_style' in data: app_state['bar_style'] = data['bar_style']
        if 'bar_color' in data: app_state['bar_color'] = data['bar_color']
        if 'particle_speed' in data: app_state['particle_speed'] = data['particle_speed']
        return jsonify({"status": "success", "state": app_state})

    gestures_info = {"Left": "No Hand", "Right": "No Hand"}
    label_map = {
        "Thumb_Up": "Thumbs Up", "Thumb_Down": "Thumbs Down",
        "Closed_Fist": "Fist", "Open_Palm": "Flat Hand"
    }

    current_res = None
    with result_lock:
        current_res = latest_result

    if current_res is not None and current_res.hand_landmarks:
        try:
            if gestures_info["Left"] == "No Hand":
                for idx, hand_landmarks in enumerate(current_res.hand_landmarks):
                    raw_handedness = current_res.handedness[idx][0].category_name
                    corrected_handedness = "Right" if raw_handedness == "Left" else "Left"

                    gesture = "Unknown"
                    if (current_res.gestures and len(current_res.gestures) > idx and len(current_res.gestures[idx]) > 0):
                        top_g = current_res.gestures[idx][0].category_name
                        gesture = label_map.get(top_g, top_g)

                    custom_g = detect_custom_gestures(hand_landmarks)
                    if custom_g: gesture = custom_g
                    gestures_info[corrected_handedness] = gesture
        except Exception:
            pass

    game_status = {
        "drive_over": drive_engine.game_over,
        "drive_new_hs": drive_engine.is_new_high_score,
        "drive_score": drive_engine.score,
        "laser_over": game_engine.game_over,
        "laser_new_hs": game_engine.is_new_high_score,
        "laser_score": game_engine.score
    }

    return jsonify({
        "state": app_state,
        "gestures": gestures_info,
        "high_scores": high_scores,
        "game_status": game_status
    })

@app.route('/api/exit', methods=['POST'])
def exit_app():
    def shutdown():
        time.sleep(0.5)
        os._exit(0)
    threading.Thread(target=shutdown).start()
    return jsonify({"status": "closed"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)

    