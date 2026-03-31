#!/usr/bin/env python3
"""
ROS 2 Gesture Controller Node
==============================
Node: turtle_gesture_controller
Topic: /turtle1/cmd_vel (geometry_msgs/msg/Twist)

Workflow:
1. Capture frame from webcam.
2. Preprocess (BGR→Gray, Resize, Normalize).
3. Torch inference → class index.
4. Sliding window (voting) to stabilize movement.
5. Publish Twist message based on vote.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

import cv2
import torch
import numpy as np
from collections import deque

# Import the model from the local directory (assumed relative or in PYTHONPATH)
import sys
import os

# Add the directory containing model.py to path
current_dir = os.path.dirname(os.path.abspath(__file__))
# We need model.py which is in tp1/
tp1_dir = os.path.dirname(os.path.dirname(current_dir))
if tp1_dir not in sys.path:
    sys.path.append(tp1_dir)

try:
    from model import GestureCNN
except ImportError:
    # If not found, use a relative path trick or assume it's in the same folder during dev
    sys.path.append(current_dir)
    from model import GestureCNN

class TurtleGestureController(Node):
    def __init__(self):
        super().__init__('turtle_gesture_controller')
        
        # Publisher for turtle movement
        self.publisher_ = self.create_publisher(Twist, '/turtle1/cmd_vel', 10)
        
        # ROS loop timer (10 Hz)
        self.timer = self.create_timer(0.1, self.timer_callback)
        
        # Setup OpenCV Capture
        self.cap = cv2.VideoCapture(0)
        
        # Load Model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GestureCNN().to(self.device)
        
        model_path = os.path.join(tp1_dir, "gesture_model.pth")
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.get_logger().info(f"Loaded model from {model_path}")
        else:
            self.get_logger().warn(f"Model file {model_path} not found! Prediction will be random.")
            
        self.model.eval()
        
        # Sliding window for stabilization (voting system)
        self.window_size = 5
        self.predictions = deque(maxlen=self.window_size)
        
        # Mapping: 0:up, 1:down, 2:left, 3:right
        self.class_names = ["up", "down", "left", "right"]
        
        self.get_logger().info("Turtle Gesture Controller started.")

    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        # 1. Preprocess
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        roi_half = 100
        roi = frame[cy-roi_half:cy+roi_half, cx-roi_half:cx+roi_half]
        
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64, 64))
        
        # Convert to Tensor: (1, 1, 64, 64)
        img_tensor = torch.from_numpy(resized).float().unsqueeze(0).unsqueeze(0)
        img_tensor = (img_tensor / 255.0 - 0.5) / 0.5 # Normalize to [-1, 1]
        img_tensor = img_tensor.to(self.device)
        
        # 2. Inference
        with torch.no_grad():
            output = self.model(img_tensor)
            _, pred = torch.max(output, 1)
            prediction = pred.item()
            
        # 3. Voting
        self.predictions.append(prediction)
        
        # Get most frequent prediction in window
        if len(self.predictions) == self.window_size:
            counts = np.bincount(list(self.predictions), minlength=4)
            voted_class = np.argmax(counts)
            
            # Show live feedback
            label = self.class_names[voted_class]
            cv2.putText(frame, f"Gesture: {label}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.rectangle(frame, (cx-roi_half, cy-roi_half), (cx+roi_half, cy+roi_half), (0, 255, 0), 2)
            cv2.imshow("Gesture Control", frame)
            cv2.waitKey(1)
            
            # 4. Command Turtle
            self.send_command(voted_class)

    def send_command(self, class_idx):
        msg = Twist()
        
        # Up (0), Down (1), Left (2), Right (3)
        if class_idx == 0:   # Up -> Move Forward
            msg.linear.x = 2.0
            msg.angular.z = 0.0
        elif class_idx == 1: # Down -> Move Backward
            msg.linear.x = -2.0
            msg.angular.z = 0.0
        elif class_idx == 2: # Left -> Rotate CCW
            msg.linear.x = 0.0
            msg.angular.z = 1.0
        elif class_idx == 3: # Right -> Rotate CW
            msg.linear.x = 0.0
            msg.angular.z = -1.0
            
        self.publisher_.publish(msg)

    def __del__(self):
        if hasattr(self, 'cap'):
            self.cap.release()
        cv2.destroyAllWindows()

def main(args=None):
    rclpy.init(args=args)
    node = TurtleGestureController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
