import cv2
import numpy as np

def calculate_severity(image_path):
    """
    Calculate disease severity based on infected area percentage.
    Returns:
        severity_level (str)
        infected_percentage (float)
    """

    # Read image
    image = cv2.imread(image_path)

    if image is None:
        return "Unknown", 0

    # Resize image for faster processing
    image = cv2.resize(image, (256, 256))

    # Convert to HSV color space
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    """
    Detect unhealthy regions.
    These ranges roughly detect:
    - brown spots
    - yellow disease patches
    """

    # Lower and upper HSV ranges for diseased areas
    lower_brown = np.array([10, 50, 20])
    upper_brown = np.array([30, 255, 200])

    lower_yellow = np.array([20, 40, 40])
    upper_yellow = np.array([40, 255, 255])

    # Create masks
    brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Combine masks
    disease_mask = brown_mask + yellow_mask

    # Count diseased pixels
    diseased_pixels = np.count_nonzero(disease_mask)

    # Total pixels
    total_pixels = image.shape[0] * image.shape[1]

    # Calculate infected percentage
    infected_percentage = (diseased_pixels / total_pixels) * 100

    # Determine severity
    if infected_percentage < 10:
        severity = "Mild"
    elif infected_percentage < 25:
        severity = "Moderate"
    else:
        severity = "Severe"

    return severity, round(infected_percentage, 2)