import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import math
import time
from collections import deque
from collections import deque

class GestureScrollController:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Camera setup
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Scrolling control variables
        self.last_scroll_time = 0
        self.scroll_delay = 0.033  # ~30 FPS to prevent system overload and reduce jitter
        self.max_scroll_speed = 400  # Much lower maximum speed
        self.min_angle_threshold = 15
        
        # Smoothing filter for finger data - using fixed-size deque for better memory management
        self.dy_history = deque(maxlen=5)  # Fixed size prevents memory growth
        self.angle_history = deque(maxlen=3)  # Smooth angles too
        
        # Gesture stability tracking
        self.last_stable_direction = None
        self.direction_change_threshold = 0.002  # Minimum change to register new direction
        
        # Frame counter for periodic cleanup
        self.frame_count = 0
        self.cleanup_interval = 1000  # Clean up every 1000 frames
        
    def calculate_finger_angle(self, landmarks):
        """Calculate the angle of the index finger relative to vertical"""
        tip = landmarks[8]
        dip = landmarks[7]
        
        dx = tip.x - dip.x
        dy = tip.y - dip.y
        
        # Apply smoothing to dy to reduce jitter using deque
        self.dy_history.append(dy)
        
        # Use smoothed dy for calculations - more robust averaging
        if len(self.dy_history) > 0:
            smoothed_dy = sum(self.dy_history) / len(self.dy_history)
        else:
            smoothed_dy = dy
        
        # Round to prevent floating-point precision drift
        smoothed_dy = round(smoothed_dy, 6)
        angle_rad = math.atan2(dx, -smoothed_dy)
        angle_deg = round(math.degrees(angle_rad), 2)
        
        # Smooth angles too to reduce jitter
        self.angle_history.append(angle_deg)
        if len(self.angle_history) > 0:
            smoothed_angle = sum(self.angle_history) / len(self.angle_history)
        else:
            smoothed_angle = angle_deg
        
        smoothed_angle = round(smoothed_angle, 2)
        magnitude = round(math.sqrt(dx*dx + smoothed_dy*smoothed_dy), 6)
        
        return {"angle": smoothed_angle, "dy": smoothed_dy, "magnitude": magnitude}
    
    def is_index_finger_extended(self, landmarks):
        """Check if index finger is extended (pointing gesture)"""
        tip_y = landmarks[8].y
        dip_y = landmarks[7].y
        
        segment_length = abs(tip_y - dip_y)
        
        min_extension = 0.01
        
        return segment_length > min_extension
    
    def calculate_scroll_amount(self, finger_data):
        """Calculate scroll amount based on finger direction"""
        dy = finger_data["dy"]
        angle = finger_data["angle"]
        
        abs_dy = abs(dy)
        
        min_threshold = 0.005  # Higher threshold for stability
        
        if abs_dy < min_threshold:
            return 0
        
        normalized_angle = angle % 360
        
        pointing_up = (normalized_angle >= 270) or (normalized_angle <= 90)
        
        pointing_down = (normalized_angle >= 90) and (normalized_angle <= 270)
        
        if not (pointing_up or pointing_down):
            return 0
        
        if pointing_up:
            if normalized_angle <= 90:
                dist_from_vertical = normalized_angle
            else:
                dist_from_vertical = 360 - normalized_angle
        else:
            dist_from_vertical = abs(normalized_angle - 180)
        
        vertical_factor = max(0.1, 1.0 - (dist_from_vertical / 90.0))
        
        scroll_amount = int(abs_dy * 1500 * vertical_factor)  # Reduced from 4000 to 1500 for much slower speed
        
        return min(max(1, scroll_amount), self.max_scroll_speed)
    
    def perform_scroll(self, finger_data):
        """Perform direct scrolling based on finger direction with stability checking"""
        current_time = time.time()
        
        if current_time - self.last_scroll_time < self.scroll_delay:
            return
        
        dy = finger_data["dy"]
        
        # Check for stable direction to avoid jittery direction changes
        current_direction = None
        if dy < -0.005:  # Increased threshold for more stability
            current_direction = "UP"
        elif dy > 0.005:  # Increased threshold for more stability
            current_direction = "DOWN"
        
        # Only proceed if direction is stable or has changed significantly
        if (current_direction != self.last_stable_direction and 
            abs(dy) > self.direction_change_threshold):
            self.last_stable_direction = current_direction
        
        # Only scroll if we have a stable direction
        if current_direction and current_direction == self.last_stable_direction:
            scroll_amount = self.calculate_scroll_amount(finger_data)
            
            if scroll_amount > 0:
                if current_direction == "UP":
                    pyautogui.scroll(scroll_amount)
                elif current_direction == "DOWN":
                    pyautogui.scroll(-scroll_amount)
        
        self.last_scroll_time = current_time
    
    def run(self):
        """Main loop for gesture detection and scrolling"""
        print("Hand Gesture Scroll Controller Started!")
        print("Point your index finger up or down to scroll.")
        print("The steeper the angle, the faster the scroll.")
        print("Press 'q' to quit.")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to capture frame from camera")
                break
            
            # Increment frame counter and perform periodic cleanup
            self.frame_count += 1
            if self.frame_count % self.cleanup_interval == 0:
                # Clear history to prevent long-term drift
                self.dy_history.clear()
                self.angle_history.clear()
                self.last_stable_direction = None
                print(f"Periodic cleanup performed at frame {self.frame_count}")
            
            frame = cv2.flip(frame, 1)
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            results = self.hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
                    
                    landmarks = hand_landmarks.landmark
                    
                    if self.is_index_finger_extended(landmarks):
                        finger_data = self.calculate_finger_angle(landmarks)
                        dy = finger_data["dy"]
                        angle = finger_data["angle"]
                        
                        self.perform_scroll(finger_data)
                        
                        cv2.putText(frame, f"Angle: {angle:.1f}°", 
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(frame, f"dy: {dy:.3f}", 
                                  (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        
                        normalized_angle = angle % 360
                        pointing_up = (normalized_angle >= 270) or (normalized_angle <= 90)
                        pointing_down = (normalized_angle >= 90) and (normalized_angle <= 270)
                        
                        if dy < -0.005 and pointing_up:  # Updated to match perform_scroll threshold
                            direction = "UP ↑"
                            color = (0, 255, 0)
                        elif dy > 0.005 and pointing_down:  # Updated to match perform_scroll threshold
                            direction = "DOWN ↓"
                            color = (0, 0, 255)
                        else:
                            direction = "NEUTRAL →"
                            color = (255, 255, 0)
                        
                        is_scrolling = abs(dy) > 0.005 and (pointing_up or pointing_down)  # Updated threshold
                        
                        if is_scrolling:
                            scroll_amount = self.calculate_scroll_amount(finger_data)
                            cv2.putText(frame, f"Scrolling {direction} (Speed: {scroll_amount})", 
                                      (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                            cv2.putText(frame, f"Raw dy: {abs(dy):.4f}", 
                                      (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        else:
                            cv2.putText(frame, f"Direction: {direction}", 
                                      (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    else:
                        cv2.putText(frame, "Point with index finger", 
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            else:
                cv2.putText(frame, "No hand detected", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            cv2.putText(frame, "Press 'q' to quit", 
                      (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Gesture Scroll Controller', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    controller = GestureScrollController()
    controller.run()