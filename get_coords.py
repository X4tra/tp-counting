import cv2

# 1. Change this to the name of your new video file
video_path = 'finalvehicle.mp4' 

def click_event(event, x, y, flags, params):
    # Check if the left mouse button was clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        # Print the coordinate to the terminal in a ready-to-copy format
        print(f"({x}, {y}),")
        
        # Draw a small red dot where you clicked so you can see your shape
        cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)
        cv2.imshow('Coordinate Finder', frame)

# Open the video and grab the very first frame
cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()

if not ret:
    print("Error: Could not read the video file.")
    exit()

frame = cv2.resize(frame, (600, 480))
frame = cv2.flip(frame, 1)

print("--- COORD FINDER ACTIVE ---")
print("Click 4 points in a circle (e.g., Top-Left, Top-Right, Bottom-Right, Bottom-Left)")
print("Press ANY KEY on your keyboard to close the window when done.\n")

cv2.imshow('Coordinate Finder', frame)
cv2.setMouseCallback('Coordinate Finder', click_event)

# Keep window open until a key is pressed
cv2.waitKey(0)
cv2.destroyAllWindows()
cap.release()