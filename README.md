# TP1: Hand Gesture Turtlesim Control

This project uses a CNN to control the ROS 2 Turtlesim node via real-time hand gestures.

## Mathematical Logic for Twist Values

The `geometry_msgs/msg/Twist` message uses two main components for planar movement:
- `linear.x`: Velocity in the forward/backward direction (m/s).
- `angular.z`: Rotational velocity around the vertical axis (rad/s).

**Values used:**
- **UP**: `linear.x = 2.0` (Fast forward)
- **DOWN**: `linear.x = -2.0` (Fast backward)
- **LEFT**: `angular.z = 1.0` (Counter-clockwise rotation)
- **RIGHT**: `angular.z = -1.0` (Clockwise rotation)

These values provide a balance between responsive control and smooth movement within the Turtlesim window.

## Usage

1. **Collect Data**:
   ```bash
   python3 collect_data.py
   ```
   Press `u, d, l, r` to capture images for each class.

2. **Train Model**:
   ```bash
   python3 train.py
   ```
   This generates `gesture_model.pth`.

3. **Run ROS 2 Node**:
   Ensure the `py_pubsub` package is in your `colcon` workspace (`~/ros2_ws/src`).
   ```bash
   cd ~/ros2_ws
   colcon build --packages-select py_pubsub
   source install/setup.bash
   # Terminal 1
   ros2 run turtlesim turtlesim_node
   # Terminal 2
   ros2 run py_pubsub turtle_gesture_controller
   ```
