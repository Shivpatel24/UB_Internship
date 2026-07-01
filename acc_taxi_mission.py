import sys
import os
import time
import math
import numpy as np
import cv2
import random
import threading
from ultralytics import YOLO
# Ensure Quanser Python libraries can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "Quanser_Academic_Resources/0_libraries/python")))
import sys
import os
acc_2025_phase1_main_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if acc_2025_phase1_main_path not in sys.path:
    sys.path.append(acc_2025_phase1_main_path)
comp_code_control_path = os.path.join(acc_2025_phase1_main_path, "Competition code", "Control")
if comp_code_control_path not in sys.path:
    sys.path.append(comp_code_control_path)
from utils.path_plan import TrajectoryPlanner
from core.roadmap import ACCRoadMap2
from qvl.qlabs import QuanserInteractiveLabs
from qvl.qcar2 import QLabsQCar2
from qvl.traffic_light import QLabsTrafficLight
from qvl.person import QLabsPerson
from qvl.traffic_cone import QLabsTrafficCone
# Import official Setup_Real_Scenario map builder
scenario_path = r"C:\Codes\Quanser\ACC-Competition-2025-main\Docker\virtual_qcar2\python\Base_Scenarios_Python"
if scenario_path not in sys.path:
    sys.path.append(scenario_path)
os.environ['RTMODELS_DIR'] = '/tmp'
import qvl.real_time
qvl.real_time.QLabsRealTime.start_real_time_model = lambda self, path: None
import Setup_Real_Scenario
# ==========================================
# 1. ENUMS & CONSTANTS
# ==========================================
class FSMState:
    STATE_IDLE_HUB = 0
    STATE_NAV_TO_PICKUP = 1
    STATE_PASSENGER_LOADING = 2
    STATE_NAV_TO_DROPOFF = 3
    STATE_RETURN_TO_HUB = 4
    STATE_PATROLLING = 5
# Map coordinates for Node 10, Node 20, Node 22
TAXI_HUB_ZONE = (-1.26, -0.452) # Node 10
PICK_UP_ZONE = (0.0, 4.42)      # Node 20
DROP_OFF_ZONE = (0.509, 0.490)  # Node 22 (approximate, we don't know the exact x,y, but it's Node 22. Wait, the global planner handles node numbers directly!)
# We actually don't need exact coords for DROP_OFF_ZONE if we just route to node 22.
# Nodes to choose randomly from
VALID_NODES = [0, 2, 4, 8, 10, 14, 20, 23]
# ==========================================
# 2. PERCEPTION & TRAFFIC COMPLIANCE
# ==========================================
class PerceptionSystem:
    """Handles visual data and LiDAR for obstacle avoidance and traffic compliance."""
    def __init__(self, qcar):
        self.qcar = qcar
        self.lidar_safety_bbox = {"width": 1.0, "length": 2.0} # meters ahead of vehicle
        self.last_steering = 0.0 # Memory for when lane lines disappear
        self.last_error = 0.0
        self.smoothed_center_x = 320.0 # Smooths pixel noise to prevent derivative oscillation
        self.planner = TrajectoryPlanner()
        self.lane_boundaries_xz = []
        
        # Load the YOLO model
        model_path = r"C:\Codes\Quanser\Competition code\Detection\data.pt"
        self.yolo_model = YOLO(model_path)
        
        # Asynchronous YOLO inference state
        self.latest_image = None
        self.latest_detected_objects = []
        self.latest_tl_state = None
        self.latest_boxes = []
        self.latest_person_bbox = None
        self.vision_lock = threading.Lock()
        
        self.person_yolo_model = YOLO('yolov8n.pt')
        
        self.vision_thread = threading.Thread(target=self._yolo_worker, daemon=True)
        self.vision_thread.start()
        
    def _yolo_worker(self):
        while True:
            img = None
            with self.vision_lock:
                if self.latest_image is not None:
                    img = self.latest_image.copy()
            
            if img is not None:
                h, w = img.shape[:2]
                crop_h = int(h * 0.95)
                crop_img = img[:crop_h, :]
                # Lower YOLO confidence threshold to 0.2 so small/distant traffic lights are not dropped before filtering
                results = self.yolo_model(crop_img, conf=0.2, verbose=False)
                person_results = self.person_yolo_model(crop_img, conf=0.25, verbose=False)
                
                detected_objects = []
                boxes_to_draw = []
                tl_state = None
                person_bbox = None
                
                for result in person_results:
                    if result.boxes is None: continue
                    for box in result.boxes:
                        if int(box.cls[0]) == 0: # 0 is 'person' in COCO dataset
                            px1, py1, px2, py2 = map(int, box.xyxy[0])
                            detected_objects.append("PERSON")
                            boxes_to_draw.append((px1, py1, px2, py2, "Person", float(box.conf[0]), (255, 100, 100)))
                            person_bbox = (px1, py1, px2, py2)
                
                
                for result in results:
                    if result.boxes is None:
                        continue
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        label = self.yolo_model.names[cls_id]
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        area = (x2 - x1) * (y2 - y1)
                        
                        is_valid = True
                        
                        if label in ['Stop', 'Yield', 'Roundabout']:
                            if confidence < 0.98:
                                is_valid = False
                        elif label in ['Redlight', 'Greenlight', 'Yellowlight']:
                            if confidence < 0.85:
                                is_valid = False
                        else:
                            # Moderate noise filtering for QLabs Simulator
                            if confidence < 0.60:
                                is_valid = False
                            
                        if label in ['Redlight', 'Greenlight', 'Yellowlight']:
                            if area < 150: # Lights are typically smaller
                                is_valid = False
                        else:
                            if area < 1000: # Increase area to ensure car is closer to the sign
                                is_valid = False
                                
                        if is_valid:
                            color = (0, 255, 255)
                            if label == 'Stop':
                                detected_objects.append("STOP")
                                color = (0, 0, 255)
                            elif label == 'Yield':
                                detected_objects.append("YIELD")
                                color = (180, 0, 180)
                            elif label == 'Crosswalk':
                                detected_objects.append("CROSSWALK")
                                color = (255, 200, 0)
                            elif label == 'Redlight':
                                detected_objects.append("TL_RED")
                                color = (0, 0, 255)
                            elif label == 'Yellowlight':
                                detected_objects.append("TL_YELLOW")
                                color = (0, 255, 255)
                            elif label == 'Greenlight':
                                detected_objects.append("TL_GREEN")
                                color = (0, 255, 0)
                            elif label == 'Roundabout':
                                detected_objects.append("ROUNDABOUT")
                                color = (0, 165, 255)
                                
                            boxes_to_draw.append((x1, y1, x2, y2, label, confidence, color))
                        else:
                            # Pass invalid boxes to be drawn in grey so the user can debug the filter
                            boxes_to_draw.append((x1, y1, x2, y2, label, confidence, (160, 160, 160)))
                
                if "TL_RED" in detected_objects:
                    tl_state = "RED"
                elif "TL_YELLOW" in detected_objects:
                    tl_state = "YELLOW"
                elif "TL_GREEN" in detected_objects:
                    tl_state = "GREEN"
                    
                with self.vision_lock:
                    self.latest_detected_objects = detected_objects
                    self.latest_tl_state = tl_state
                    self.latest_boxes = boxes_to_draw
                    self.latest_person_bbox = person_bbox
            
            # Small sleep to yield thread
            time.sleep(0.01)

    def detect_crosswalk_and_traffic_lights(self):
        # We now use the geometric TrafficLawManager approach to avoid HSV false positives from the background!
        return False
    def check_roundabout_yield(self):
        """
        Monitors the roundabout sector (bottom-right of the map) using sensor fusion.
        Ensures the vehicle yields to oncoming traffic from the left.
        """
        # --- PLACEHOLDER FOR YIELD LOGIC ---
        yield_required = False
        return yield_required
    def process_lidar_for_obstacles(self):
        """
        Parses 2D LiDAR point cloud. If an obstacle enters the bounding box, 
        returns True and the lateral offset to steer away.
        """
        success, angles, distances = self.qcar.get_lidar(samplePoints=400)
        if not success:
            return False, 0.0
            
        lidar_img = np.zeros((400, 400, 3), dtype=np.uint8)
        # Draw car at center
        cv2.circle(lidar_img, (200, 200), 5, (0, 255, 0), -1)
        
        obstacle_detected = False
        obstacle_y = 0.0
        for i in range(len(angles)):
            angle = angles[i]
            dist = distances[i]
            
            # Normalize angle to [-pi, pi]
            if angle > math.pi:
                angle -= 2 * math.pi
                
            x_local = dist * math.cos(angle)
            y_local = dist * math.sin(angle)
            
            px = int(200 - y_local * 100) # 100 pixels per meter, y is left
            py = int(200 - x_local * 100) # x is forward
            
            if 0 <= px < 400 and 0 <= py < 400:
                cv2.circle(lidar_img, (px, py), 1, (255, 255, 255), -1)
            
            # Check front cone: +/- 0.5 rad
            if abs(angle) < 0.5 and 0.05 < dist < 0.7:
                # Fixed geometric lane boundary
                lane_right_y = -0.35
                lane_left_y = 0.35
                
                # Draw the fixed lane boundaries on LiDAR
                rb_px = int(200 - lane_right_y * 100)
                lb_px = int(200 - lane_left_y * 100)
                if 0 <= rb_px < 400 and 0 <= py < 400:
                    cv2.circle(lidar_img, (rb_px, py), 1, (255, 0, 0), -1)
                if 0 <= lb_px < 400 and 0 <= py < 400:
                    cv2.circle(lidar_img, (lb_px, py), 1, (255, 0, 0), -1)

                if 0.1 < x_local < 0.7 and lane_right_y <= y_local <= lane_left_y:
                    obstacle_detected = True
                    obstacle_y = y_local
                    if 0 <= px < 400 and 0 <= py < 400:
                        cv2.circle(lidar_img, (px, py), 4, (0, 0, 255), -1)
                        
        cv2.imshow("LiDAR View", lidar_img)
        cv2.waitKey(1)
                    
        return obstacle_detected, obstacle_y
    def detect_traffic_signs_and_lights(self, img):
        """
        Retrieves the latest YOLO detections from the background thread and draws them.
        This ensures the main Pure Pursuit control loop is never blocked!
        """
        if img is None:
            return [], None, img
            
        with self.vision_lock:
            self.latest_image = img.copy()
            detected_objects = list(self.latest_detected_objects)
            tl_state = self.latest_tl_state
            boxes_to_draw = list(self.latest_boxes)
            
        # Draw bounding boxes dynamically onto the live video feed
        for box in boxes_to_draw:
            x1, y1, x2, y2, label, conf, color = box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, f"{label} {conf:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
        # Draw text on the image for visualization based on the latest background detection
        if tl_state:
            color = (0, 255, 0) if tl_state == "GREEN" else ((0, 255, 255) if tl_state == "YELLOW" else (0, 0, 255))
            cv2.putText(img, f"TL: {tl_state}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
        if detected_objects:
            cv2.putText(img, f"Signs: {','.join(detected_objects)}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
            
        return detected_objects, tl_state, img
    def compute_vision_steering(self):
        """
        Processes front CSI camera using full-width OpenCV logic for maximum robustness.
        """
        success, img = self.qcar.get_image(self.qcar.CAMERA_CSI_FRONT)
        if not success or img is None:
            return self.last_steering, 0
            
        # Resize to standard robust processing resolution
        img_processed = cv2.resize(img, (640, 360))
        hsv = cv2.cvtColor(img_processed, cv2.COLOR_BGR2HSV)
        
        # Filter for yellow lane
        lower_yellow = np.array([10, 30, 40])
        upper_yellow = np.array([45, 255, 255])
        mask_y = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        # Full width ROI!
        roi_y = mask_y[200:340, :]
        pts_y = np.argwhere(roi_y > 0)
        
        kp = 0.012
        kd = 0.025
        
        if len(pts_y) > 40:
            raw_center = np.mean(pts_y[:, 1])
            # Smooth the pixel detection to stop the kd term from amplifying camera noise into violent zig-zags
            self.smoothed_center_x = 0.6 * self.smoothed_center_x + 0.4 * raw_center
            
            error = self.smoothed_center_x - 120 
            
            # Cap derivative to prevent violent jerks
            derivative = error - self.last_error
            derivative = np.clip(derivative, -25, 25)
            
            steering = (error * kp) + (derivative * kd)
            
            self.last_error = error
            self.last_steering = np.clip(steering, -0.58, 0.58)
            return self.last_steering, 2 # Yellow line active
            
        # If no yellow line, we are blind (in an intersection or lost)
        # Removed the dangerous white-line fallback because it catches sidewalks and crosswalks!
        self.last_error = 0.0
        return self.last_steering, 0 # Blind
# ==========================================
# 3. STATE ESTIMATION
# ==========================================
class LocalizationEKF:
    """Extended Kalman Filter (EKF) combining wheel encoder odometry and IMU."""
    def __init__(self):
        self.x = np.zeros(3) # State: [x, y, yaw]
        self.P = np.eye(3)   # Covariance matrix
        
        # Noise Covariances
        self.Q = np.diag([0.1, 0.1, 0.05]) # Process noise
        self.R = np.diag([0.5, 0.5, 0.1])  # Measurement noise
        
    def predict(self, v, omega, dt):
        """Predict step using kinematic unicycle model."""
        self.x[0] += v * math.cos(self.x[2]) * dt
        self.x[1] += v * math.sin(self.x[2]) * dt
        self.x[2] += omega * dt
        
        # Jacobian F
        F = np.eye(3)
        F[0, 2] = -v * math.sin(self.x[2]) * dt
        F[1, 2] = v * math.cos(self.x[2]) * dt
        
        self.P = F @ self.P @ F.T + self.Q
        
    def update(self, z):
        """Update step using external measurements (e.g., visual odometry, simulated GPS)."""
        H = np.eye(3)
        y = z - self.x
        
        # Normalize angle error between -pi and pi
        y[2] = math.atan2(math.sin(y[2]), math.cos(y[2]))
        
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        
        self.x = self.x + K @ y
        self.P = (np.eye(3) - K @ H) @ self.P
# ==========================================
# 4. CONTROL & LOCAL PLANNING
# ==========================================
class PurePursuitController:
    """Lateral control using Pure Pursuit algorithm."""
    def __init__(self, wheelbase=0.256, lookahead_dist=0.6):
        self.L = wheelbase
        self.Ld = lookahead_dist
        self.current_wp_index = 0
        
    def compute_steering(self, current_pose, path_waypoints):
        """
        Calculates steering angle to track the defined waypoint graph.
        """
        if not path_waypoints or self.current_wp_index >= len(path_waypoints) - 1:
            return 0.0, True
            
        # Find nearest point on path to prevent looping back
        xy = np.array([current_pose[0], current_pose[1]])
        local_path = np.array(path_waypoints[self.current_wp_index:self.current_wp_index+100])
        nearest_offset = int(np.argmin(np.linalg.norm(local_path - xy, axis=1)))
        self.current_wp_index += nearest_offset
        
        target_index = self.current_wp_index
        while target_index < len(path_waypoints) - 1:
            target_x, target_y = path_waypoints[target_index]
            dist = math.hypot(target_x - current_pose[0], target_y - current_pose[1])
            if dist >= self.Ld:
                break
            target_index += 1
            
        target_x, target_y = path_waypoints[target_index]
        
        # Compute heading error to target
        alpha = math.atan2(target_y - current_pose[1], target_x - current_pose[0]) - current_pose[2]
        alpha = (alpha + math.pi) % (2.0 * math.pi) - math.pi
        
        # Pure Pursuit geometry (matching acc_taxi_controller.py)
        distance = max(math.hypot(target_x - current_pose[0], target_y - current_pose[1]), 1e-3)
        steering_angle = math.atan2(2.0 * self.L * math.sin(alpha), distance)
        
        # QCar max steering angle is ~0.58 rad (approx 33 degrees)
        return np.clip(steering_angle, -0.58, 0.58), False
# ==========================================
# 5. MISSION PLANNER & STATE MACHINE
# ==========================================
class AutonomousTaxiMission:
    def __init__(self):
        self.state = FSMState.STATE_IDLE_HUB
        self.qlabs = QuanserInteractiveLabs()
        self.car = None
        self.perception = None
        self.localization = LocalizationEKF()
        
        self.dt = 0.01 # 100Hz loop for maximum smoothness
        self.current_velocity = 0.0
        
        # Restore Pure Pursuit lookahead for smoother driving
        self.pure_pursuit = PurePursuitController(lookahead_dist=0.6)
        self.roadmap = ACCRoadMap2()
        
        self.start_time = time.time()
        self.last_light_phase = -1
        self.traffic_lights = []
        self.first_person_spawned = False
        
    def setup_sim(self):
        print("Connecting to QLabs...")
        if not self.qlabs.open("localhost"):
            print("Error: Could not connect to QLabs. Ensure QLabs.app is open.")
            return False
        
        print("Building the Predefined Official ACC Competition Map...")
        self.car = Setup_Real_Scenario.setup(self.qlabs)
        
        print("Spawning Active Traffic Lights...")
        for i in range(4):
            tl = QLabsTrafficLight(self.qlabs)
            self.traffic_lights.append(tl)
            
        self.traffic_lights[0].spawn_id_degrees(actorNumber=1, location=[0.6, 1.55, 0.006], rotation=[0,0,0], scale=[0.1, 0.1, 0.1], configuration=0, waitForConfirmation=False)
        self.traffic_lights[1].spawn_id_degrees(actorNumber=2, location=[-0.6, 1.28, 0.006], rotation=[0,0,90], scale=[0.1, 0.1, 0.1], configuration=0, waitForConfirmation=False)
        self.traffic_lights[2].spawn_id_degrees(actorNumber=3, location=[-0.37, 0.3, 0.006], rotation=[0,0,180], scale=[0.1, 0.1, 0.1], configuration=0, waitForConfirmation=False)
        self.traffic_lights[3].spawn_id_degrees(actorNumber=4, location=[0.75, 0.48, 0.006], rotation=[0,0,-90], scale=[0.1, 0.1, 0.1], configuration=0, waitForConfirmation=True)
            
        print("Spawning Obstacles...")
        # Cone removed as requested
        
        self.car.possess(self.car.CAMERA_TRAILING)
        self.perception = PerceptionSystem(self.car)
        return True
    def generate_path(self, start, end):
        """
        Generates a list of waypoints from start to end.
        In production, this queries a directed graph of the Quanzhou map using A* or Dijkstra.
        """
        # --- PLACEHOLDER FOR ROUTING ---
        print(f"--> Global Planner: Generating path from {start} to {end}")
        return [end]
    def execute_trajectory_tracking(self, target_destination):
        """
        Executes one loop of sensing, planning, and control using Vision.
        Returns True if the destination has been reached within a radius threshold.
        """
        # 1. Traffic Lights are visually managed by Setup_Real_Scenario.py. We only read them.
        # 1. Animate the Traffic Lights (Non-blocking) so they actually cycle visually in the simulator.
        # This provides the physical visual stimulus for our OpenCV perception system to detect.
        elapsed = int(time.time() - self.start_time)
        phase = (elapsed // 5) % 4
        if phase != self.last_light_phase and len(self.traffic_lights) == 4:
            if phase == 0:
                self.traffic_lights[0].set_color(color=QLabsTrafficLight.COLOR_RED)
                self.traffic_lights[2].set_color(color=QLabsTrafficLight.COLOR_RED)
                self.traffic_lights[1].set_color(color=QLabsTrafficLight.COLOR_GREEN)
                self.traffic_lights[3].set_color(color=QLabsTrafficLight.COLOR_GREEN)
            elif phase == 1:
                self.traffic_lights[1].set_color(color=QLabsTrafficLight.COLOR_YELLOW)
                self.traffic_lights[3].set_color(color=QLabsTrafficLight.COLOR_YELLOW)
            elif phase == 2:
                self.traffic_lights[0].set_color(color=QLabsTrafficLight.COLOR_GREEN)
                self.traffic_lights[2].set_color(color=QLabsTrafficLight.COLOR_GREEN)
                self.traffic_lights[1].set_color(color=QLabsTrafficLight.COLOR_RED)
                self.traffic_lights[3].set_color(color=QLabsTrafficLight.COLOR_RED)
            elif phase == 3:
                self.traffic_lights[0].set_color(color=QLabsTrafficLight.COLOR_YELLOW)
                self.traffic_lights[2].set_color(color=QLabsTrafficLight.COLOR_YELLOW)
            self.last_light_phase = phase
            
        # 2. State Estimation (Where are we?)
        current_pose = self.localization.x
        
        # 2. Control Fusion (Pure Pursuit + Lane Detection)
        pure_pursuit_steering, target_reached = self.pure_pursuit.compute_steering(current_pose, self.pure_pursuit.target_waypoints)
        
        vision_steering = 0.0
        vision_active = False
        if len(self.perception.lane_boundaries_xz) > 0:
            # We want to find the error in x_c. The trajectory planner returns right boundary points.
            # z_c is at index 1 in our stored tuples: (x_c, z_c)
            # Filter out x_c > 0.85 to prevent tracking the grass/sidewalk, but wide enough for curves!
            valid_x = [pt[0] for pt in self.perception.lane_boundaries_xz if 0.3 <= pt[1] <= 1.5 and pt[0] < 0.85]
            if len(valid_x) > 5:
                # The mean x coordinate of the RIGHT lane boundary
                mean_x_right = np.mean(valid_x)
                # If the car is too far left, the right boundary appears further away (e.g. 0.45m).
                # We need a NEGATIVE error to steer right. So error = TARGET - ACTUAL.
                # Added a tiny offset from the exact center (0.32m) to keep the car steady.
                error_x = 0.32 - mean_x_right
                
                # Proportional control for vision steering (reduced gain so it moves very little!)
                vision_steering = error_x * 0.15
                # Strictly cap the vision micro-corrections so it doesn't overpower Pure Pursuit
                vision_steering = np.clip(vision_steering, -0.15, 0.15)
                vision_active = True
                
        # Steering Mode Switcher
        if abs(pure_pursuit_steering) > 0.25:
            # INTERSECTION ROUTING MODE: Dijkstra's path requires a sharp turn!
            steering = pure_pursuit_steering
            print(f"[STEERING] Routing (Intersection) -> Pure Pursuit: {steering:.2f}         ", end="\r")
        elif vision_active:
            # FUSED LANE FOLLOWING MODE: Pure Pursuit is the Feed-Forward Base. Vision is additive Feedback.
            steering = pure_pursuit_steering + vision_steering
            steering = np.clip(steering, -0.58, 0.58)
            print(f"[STEERING] Fused! PP: {pure_pursuit_steering:.2f} | Vision: {vision_steering:.2f} | Final: {steering:.2f}   ", end="\r")
        else:
            # FALLBACK MODE: Lost lane lines on straightaway, use GPS fallback
            steering = pure_pursuit_steering
            print(f"[STEERING] Fallback -> Pure Pursuit: {steering:.2f}               ", end="\r")
        
        if target_reached:
            return True
            
        target_v = 0.5 * math.cos(steering)
        
        # 3. Traffic Law Manager (Geometric Intersection Logic)
        heading = current_pose[2]
        x, y = current_pose[0], current_pose[1]
        
        # Check for pedestrians and obstacles via LiDAR
        obstacle_detected, obstacle_y = self.perception.process_lidar_for_obstacles()
        # Normalize heading to [-pi, pi]
        heading = (heading + math.pi) % (2 * math.pi) - math.pi
        
        # Determine general direction of travel using heading
        is_east = abs(heading) <= math.pi/4
        is_west = abs(heading) >= 3*math.pi/4 or heading <= -3*math.pi/4
        is_north = math.pi/4 < heading < 3*math.pi/4
        is_south = -3*math.pi/4 < heading < -math.pi/4
        # Intersection bounding box (updated to exact traffic light coordinates)
        box_min_x, box_max_x = -0.651, 0.875
        box_min_y, box_max_y = 0.153, 1.853
        stop_dist = 0.75
        
        in_stop_zone = False
        in_detection_zone = False # Look at the light 4.0 meters early
        
        if is_north and (box_min_x <= x <= box_max_x + 0.5):
            if (box_min_y - stop_dist <= y <= box_min_y + 0.5): in_stop_zone = True
            if (box_min_y - 4.0 <= y <= box_min_y + 0.5): in_detection_zone = True
        elif is_south and (box_min_x <= x <= box_max_x + 0.5):
            if (box_max_y - 0.5 <= y <= box_max_y + stop_dist): in_stop_zone = True
            if (box_max_y - 0.5 <= y <= box_max_y + 4.0): in_detection_zone = True
        elif is_east and (box_min_y <= y <= box_max_y + 0.5):
            if (box_min_x - stop_dist <= x <= box_min_x + 0.5): in_stop_zone = True
            if (box_min_x - 4.0 <= x <= box_min_x + 0.5): in_detection_zone = True
        elif is_west and (box_min_y <= y <= box_max_y + 0.5):
            if (box_max_x - 0.5 <= x <= box_max_x + stop_dist): in_stop_zone = True
            if (box_max_x - 0.5 <= x <= box_max_x + 4.0): in_detection_zone = True

        signal_red = False
        signal_yellow = False
        
        if not hasattr(self, 'last_seen_tl_color'):
            self.last_seen_tl_color = None
            
        success, image = self.car.get_image(self.car.CAMERA_RGB)
        
        detected_signs = []
        if success:
            line_pts = self.perception.planner.line_detect(image)
            self.perception.lane_boundaries_xz = [(x, z) for (x, y, z) in line_pts]
            
            # Create a standalone Lane Detection View to debug the noisy CV mask!
            hsv_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            lane_mask = cv2.inRange(hsv_rgb, np.array([0, 0, 0]), np.array([180, 255, 100]))
            cv2.imshow("Lane Detection View", lane_mask)
                    
            detected_signs, tl_color, image = self.perception.detect_traffic_signs_and_lights(image)
            if tl_color:
                self.last_seen_tl_color = tl_color
                cv2.putText(image, f"Light: {tl_color}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow("Camera View", image)
            
            # Display Depth Camera
            success_depth, img_depth = self.car.get_image(self.car.CAMERA_DEPTH)
            if success_depth and img_depth is not None:
                if obstacle_detected:
                    cv2.putText(img_depth, f"OBSTACLE IN LANE (LIDAR)!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("Depth View", img_depth)
                
            cv2.waitKey(1)
            
        if in_detection_zone:
            if self.last_seen_tl_color == 'RED':
                signal_red = True
            elif self.last_seen_tl_color == 'YELLOW':
                signal_yellow = True
        else:
            self.last_seen_tl_color = None

        # Vision-based Stop and Yield
        in_stop_sign_zone = "STOP" in detected_signs
        in_yield_zone = "YIELD" in detected_signs
        in_roundabout_zone = "ROUNDABOUT" in detected_signs

        if not hasattr(self, 'clearing_intersection'):
            self.clearing_intersection = False
            
        if in_stop_zone:
            if self.last_seen_tl_color == 'GREEN':
                self.clearing_intersection = True
            elif self.last_seen_tl_color in ['RED', 'YELLOW']:
                self.clearing_intersection = False
        else:
            self.clearing_intersection = False
            
        # Action Selection Priority:
        # 1. Traffic Light Stop (if red, or if yellow and not clearing)
        # 2. Stop Sign (1s pause)
        # 3. Yield Sign (0.5s pause)
        # 4. Pure Pursuit Driving
        
        if in_stop_zone and not self.clearing_intersection and (signal_red or signal_yellow):
            target_v = 0.0
            print("[TRAFFIC] Stop light! Waiting before walkway...          ", end="\r")
        elif in_stop_sign_zone:
            if not hasattr(self, 'stop_arrival_time'):
                self.stop_arrival_time = time.time()
            time_waited = time.time() - self.stop_arrival_time
            if time_waited < 1.0:
                target_v = 0.0
                print(f"[TRAFFIC] Stop sign! Waiting 1s. Waited={time_waited:.1f}s ", end="\r")
            else:
                target_v = 0.5 * math.cos(steering)
        elif in_yield_zone:
            if not hasattr(self, 'yield_arrival_time'):
                self.yield_arrival_time = time.time()
            time_waited = time.time() - self.yield_arrival_time
            if time_waited < 0.5:
                target_v = 0.0
                print(f"[TRAFFIC] Yield sign! Waiting 0.5s. Waited={time_waited:.1f}s ", end="\r")
            else:
                target_v = 0.5 * math.cos(steering)
        elif in_roundabout_zone:
            if not hasattr(self, 'roundabout_arrival_time'):
                self.roundabout_arrival_time = time.time()
            time_waited = time.time() - self.roundabout_arrival_time
            if time_waited < 1.0:
                target_v = 0.25 * math.cos(steering)
                print(f"[TRAFFIC] Roundabout! Slowing down. Waited={time_waited:.1f}s ", end="\r")
            else:
                target_v = 0.5 * math.cos(steering)
        else:
            target_v = 0.5 * math.cos(steering)
            
        # Apply obstacle avoidance swerve
        if obstacle_detected:
            print(f"[OBSTACLE] Obstacle detected at y={obstacle_y:.2f}! (Swerving disabled)  ", end="\r")
            
        # Clear timers when leaving zones
        if not in_stop_sign_zone and hasattr(self, 'stop_arrival_time'):
            delattr(self, 'stop_arrival_time')
        if not in_yield_zone and hasattr(self, 'yield_arrival_time'):
            delattr(self, 'yield_arrival_time')
        if not in_roundabout_zone and hasattr(self, 'roundabout_arrival_time'):
            delattr(self, 'roundabout_arrival_time')
        
        # QLabs handles low-level speed control internally, so we pass target directly
        self.current_velocity = target_v
        
        # Invert steering because QLabs virtual vehicle expects reversed steering relative to the map coordinate math
        actual_steer_command = -float(steering)
        
        # 3. Actuate Vehicle AND fetch new state
        status, loc, rot, _, _ = self.car.set_velocity_and_request_state(
            forward=float(self.current_velocity),
            turn=actual_steer_command,
            headlights=255, 
            leftTurnSignal=0, 
            rightTurnSignal=0,
            brakeSignal=255 if self.current_velocity == 0.0 else 0, 
            reverseSignal=0
        )
            
        if not status:
            return False
            
        # 3. State Estimation & FSM Progression
        current_pose_meas = np.array([loc[0], loc[1], rot[2]])
        self.localization.predict(self.current_velocity, 0.0, self.dt)
        self.localization.update(current_pose_meas)
        pose = self.localization.x
        
        print(f"Tracking... Pose: [X: {pose[0]:.2f}, Y: {pose[1]:.2f}, Yaw: {pose[2]:.2f}] | Speed: {self.current_velocity}", end="\r")
        
        # Check Waypoint Reached
        dist_to_target = math.hypot(target_destination[0] - pose[0], target_destination[1] - pose[1])
        reached = (dist_to_target < 1.0)
        
        return reached
        
    def run(self):
        """Main Loop running the FSM."""
        if not self.setup_sim():
            return
            
        print("\n==================================")
        print("  ACC TAXI MISSION INITIALIZED    ")
        print("==================================")
        
        try:
            while True:
                if self.state == FSMState.STATE_IDLE_HUB:
                    print("\n[IDLE_HUB] Entering patrol mode...")
                    time.sleep(2.0)
                    
                    if not hasattr(self, 'person'):
                        self.person = QLabsPerson(self.qlabs)
                    self.patrol_nodes = [0, 2, 4, 8, 10, 14, 20, 23]
                    if not self.first_person_spawned:
                        spawn_node = 4
                        self.first_person_spawned = True
                    else:
                        spawn_node = random.choice([n for n in self.patrol_nodes if n != 10])
                    
                    # Get the exact node pose to find the lane orientation (yaw)
                    nx, ny, yaw = self.roadmap.nodes[spawn_node].pose[0], self.roadmap.nodes[spawn_node].pose[1], self.roadmap.nodes[spawn_node].pose[2]
                    
                    # Offset the person slightly (0.15m) to the right of the lane center
                    offset_dist = 0.15
                    nx_footpath = nx + offset_dist * math.cos(yaw - math.pi / 2)
                    ny_footpath = ny + offset_dist * math.sin(yaw - math.pi / 2)
                    
                    self.person.spawn_id(actorNumber=0, location=[nx_footpath, ny_footpath, 0.1], rotation=[0,0,0], scale=[0.1, 0.1, 0.1], configuration=0, waitForConfirmation=True)
                    print(f"[IDLE_HUB] Spawned a new passenger at Node {spawn_node}!")
                    
                    self.patrol_index = 0
                    self.patrol_route = [0, 4, 14, 23, 20, 10]
                    self.current_patrol_node = self.patrol_route[self.patrol_index]
                    path, _ = self.roadmap.generate_path([10, self.current_patrol_node])
                    self.pure_pursuit.target_waypoints = path.tolist()
                    self.pure_pursuit.current_wp_index = 0
                    self.target_destination = path[-1]
                    
                    self.state = FSMState.STATE_PATROLLING
                    
                elif self.state == FSMState.STATE_PATROLLING:
                    # 1. Check if person is detected
                    person_bbox = None
                    with self.perception.vision_lock:
                        person_bbox = self.perception.latest_person_bbox
                    
                    if person_bbox is not None:
                        # Convert bbox to physical coordinate
                        px1, py1, px2, py2 = person_bbox
                        center_u = (px1 + px2) / 2
                        
                        # Camera properties: HFOV ~82 deg. 
                        # Left side of image (u<320) corresponds to positive angles in standard frame.
                        angle_rad = -((center_u - 320) / 320.0) * (41.0 * math.pi / 180.0)
                        
                        # Get LIDAR distance at that angle
                        success, angles, distances = self.car.get_lidar(samplePoints=400)
                        if success:
                            idx = np.argmin(np.abs(angles - angle_rad))
                            dist = distances[idx]
                            
                            # Filter out noisy detections far away
                            if dist < 30.0:
                                pose = self.localization.x
                                car_x, car_y, car_yaw = pose[0], pose[1], pose[2]
                                
                                p_x = car_x + dist * math.cos(car_yaw + angle_rad)
                                p_y = car_y + dist * math.sin(car_yaw + angle_rad)
                                
                                print(f"\n[PATROLLING] PERSON DETECTED at ({p_x:.2f}, {p_y:.2f}) - Distance {dist:.2f}m! Rerouting...")
                                
                                # Find nearest node to person to route safely, then append person coords
                                target_node = min(VALID_NODES, key=lambda n: math.hypot(self.roadmap.nodes[n].pose[0] - p_x, self.roadmap.nodes[n].pose[1] - p_y))
                                path, _ = self.roadmap.generate_path([self.current_patrol_node, target_node])
                                wp_list = path.tolist()
                                # Do NOT append the person's exact coordinate, otherwise the car drives onto the sidewalk!
                                # wp_list.append([p_x, p_y])
                                
                                self.pure_pursuit.target_waypoints = wp_list
                                self.pure_pursuit.current_wp_index = 0
                                self.target_destination = wp_list[-1]
                                
                                # Clear the bbox so we don't immediately retrigger next loop
                                with self.perception.vision_lock:
                                    self.perception.latest_person_bbox = None
                                    
                                self.state = FSMState.STATE_NAV_TO_PICKUP
                                
                    if self.state == FSMState.STATE_PATROLLING: # if still patrolling
                        reached = self.execute_trajectory_tracking(self.target_destination)
                        if reached:
                            self.patrol_index = (self.patrol_index + 1) % len(self.patrol_route)
                            next_node = self.patrol_route[self.patrol_index]
                            path, _ = self.roadmap.generate_path([self.current_patrol_node, next_node])
                            self.current_patrol_node = next_node
                            self.pure_pursuit.target_waypoints = path.tolist()
                            self.pure_pursuit.current_wp_index = 0
                            self.target_destination = path[-1]
                    
                    time.sleep(self.dt)
                    
                elif self.state == FSMState.STATE_NAV_TO_PICKUP:
                    self.execute_trajectory_tracking(self.target_destination)
                    
                    # Stop exactly at the point
                    pose = self.localization.x
                    actual_dist = math.hypot(self.target_destination[0] - pose[0], self.target_destination[1] - pose[1])
                    if actual_dist < 0.1:
                        self.state = FSMState.STATE_PASSENGER_LOADING
                    time.sleep(self.dt)
                        
                elif self.state == FSMState.STATE_PASSENGER_LOADING:
                    print("\n[PASSENGER_LOADING] Reached pick-up. Engaging parking brake.")
                    self.car.set_velocity_and_request_state(0.0, 0.0, 1, 0, 0, 1, 0)
                    self.current_velocity = 0.0
                    
                    self.person.destroy()
                    print("[PASSENGER_LOADING] Physical person has been picked up (destroyed).")
                    print("[PASSENGER_LOADING] Waiting 3.0s...")
                    time.sleep(3.0)
                    print("[PASSENGER_LOADING] Passenger has boarded.")
                    
                    self.current_dropoff_node = 22
                    # We need the closest node to the car to route to drop-off
                    pose = self.localization.x
                    closest_current_node = min(VALID_NODES, key=lambda n: math.hypot(self.roadmap.nodes[n].pose[0] - pose[0], self.roadmap.nodes[n].pose[1] - pose[1]))
                    
                    print(f"\n--> Global Planner: Generating route to Drop-off (Node {closest_current_node} -> Node {self.current_dropoff_node})")
                    path, _ = self.roadmap.generate_path([closest_current_node, self.current_dropoff_node])
                    self.pure_pursuit.target_waypoints = path.tolist()
                    self.pure_pursuit.current_wp_index = 0
                    self.target_destination = path[-1]
                    
                    self.state = FSMState.STATE_NAV_TO_DROPOFF
                    
                elif self.state == FSMState.STATE_NAV_TO_DROPOFF:
                    reached = self.execute_trajectory_tracking(self.target_destination)
                    if reached:
                        print("\n[NAV_TO_DROPOFF] Reached drop-off zone. Passenger disembarking.")
                        self.car.set_velocity_and_request_state(0.0, 0.0, 1, 0, 0, 1, 0)
                        self.current_velocity = 0.0
                        
                        print("[NAV_TO_DROPOFF] Hypothetically dropping off passenger. Waiting 3.0s...")
                        time.sleep(3.0)
                        print("[NAV_TO_DROPOFF] Passenger has left.")
                        
                        print(f"\n--> Global Planner: Generating route to Taxi Hub (Node {self.current_dropoff_node} -> Node 10)")
                        if self.current_dropoff_node == 10:
                            path = np.array([self.target_destination])
                        else:
                            path, _ = self.roadmap.generate_path([self.current_dropoff_node, 10])
                        self.pure_pursuit.target_waypoints = path.tolist()
                        self.pure_pursuit.current_wp_index = 0
                        self.target_destination = path[-1]
                        
                        self.state = FSMState.STATE_RETURN_TO_HUB
                    time.sleep(self.dt)
                        
                elif self.state == FSMState.STATE_RETURN_TO_HUB:
                    reached = self.execute_trajectory_tracking(self.target_destination)
                    if reached:
                        print("\n[RETURN_TO_HUB] Parked gracefully at Taxi Hub. Mission Complete.")
                        self.car.set_velocity_and_request_state(0.0, 0.0, 1, 0, 0, 1, 0)
                        self.current_velocity = 0.0
                        self.state = FSMState.STATE_IDLE_HUB # Wait for next job
                    time.sleep(self.dt)
        except KeyboardInterrupt:
            print("\nMission aborted by user.")
        finally:
            print("Cleaning up vehicle state...")
            if self.car:
                self.car.set_velocity_and_request_state(0.0, 0.0, 0, 0, 0, 1, 0)
            self.qlabs.close()
            print("Simulation Closed.")
if __name__ == "__main__":
    mission = AutonomousTaxiMission()
    mission.run()