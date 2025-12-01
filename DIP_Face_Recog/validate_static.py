import cv2
import os
from face_rec_system import FaceRecSystem

def validate_static_image(image_path="test7.jpg"):
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"Error: File '{image_path}' not found.")
        print("Please place a 'test.jpg' file in the project directory.")
        return

    # Initialize system
    fr_system = FaceRecSystem()

    # Load image
    print(f"Processing {image_path}...")
    frame = cv2.imread(image_path)

    if frame is None:
        print("Error: Could not load image. Check file format.")
        return

    # Recognize faces
    face_locations, face_names = fr_system.recognize_faces(frame)

    # Draw results
    frame = fr_system.draw_results(frame, face_locations, face_names)

    # Resize for display if image is too large
    height, width = frame.shape[:2]
    max_dimension = 800
    if max(height, width) > max_dimension:
        scale = max_dimension / max(height, width)
        new_width = int(width * scale)
        new_height = int(height * scale)
        frame = cv2.resize(frame, (new_width, new_height))

    # Show result
    cv2.imshow("Validation Result", frame)
    print("Press any key to close the window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    validate_static_image()
