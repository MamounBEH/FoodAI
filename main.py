import os
import cv2
import pandas as pd
from models.calculator import FoodWeightCalculator

calc = FoodWeightCalculator()
target_id = "dish_1561662216"
BASE_DIR = 'data-set/imagery/realsense_overhead'
folder_path = os.path.join(BASE_DIR, target_id)
rgb_path = os.path.join(folder_path, 'rgb.png')

# 1. Get the mask using Color Math
mask = calc.get_color_mask(rgb_path)

if mask is not None:
    # 2. Calculate Volume
    vol = calc.calculate_volume(folder_path, mask=mask)
    
    print(f"--- Color-Math Success ---")
    print(f"Segmented Volume: {vol}")
    
    # 3. Show the result
    cv2.imshow("Color-Based Food Mask", mask)
    print("Look at the mask! It should show the salad/rice shape clearly.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Could not load image for color masking.")