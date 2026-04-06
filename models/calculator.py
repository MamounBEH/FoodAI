import cv2
import numpy as np
import os

class FoodWeightCalculator:
    def __init__(self):
        pass

    def get_color_mask(self, rgb_path):
        """Creates a mask by finding non-white/non-grey pixels."""
        img = cv2.imread(rgb_path)
        if img is None: return None
        
        # Convert to HSV (Hue, Saturation, Value) - better for color picking
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Define the range of 'Background White/Grey' to IGNORE
        # We want to catch everything that is NOT the white plate
        lower_val = np.array([0, 0, 0])      # Lower limit
        upper_val = np.array([180, 50, 200]) # Upper limit for 'greyish/white'
        
        # Create a mask of the background
        background_mask = cv2.inRange(hsv, lower_val, upper_val)
        
        # Invert it: Now the FOOD is white, and the background is black
        food_mask = cv2.bitwise_not(background_mask)
        
        # Clean up small dots (noise)
        kernel = np.ones((5,5), np.uint8)
        food_mask = cv2.morphologyEx(food_mask, cv2.MORPH_OPEN, kernel)
        
        return food_mask

    def calculate_volume(self, folder_path, mask=None):
        depth_path = os.path.join(folder_path, 'depth_raw.png')
        if not os.path.exists(depth_path): return 0
        
        depth_map = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth_map is None: return 0

        table_depth = np.max(depth_map)
        height_map = table_depth - depth_map
        height_map[height_map < 0] = 0 
        
        if mask is not None:
            mask = cv2.resize(mask, (depth_map.shape[1], depth_map.shape[0]))
            height_map = cv2.bitwise_and(height_map, height_map, mask=mask.astype(np.uint8))
            
        return np.sum(height_map)

    def get_density(self, volume, weight):
        return weight / volume if volume > 0 else 0