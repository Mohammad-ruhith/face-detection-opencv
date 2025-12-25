import cv2
import sys

# Load Haar Cascade model
cascade_path = "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

# Check if model loaded correctly
if face_cascade.empty():
    print("❌ Error: Haar Cascade file not loaded")
    print("👉 Check file name and location")
    sys.exit()

print("✅ Haar Cascade model loaded successfully")

# Start webcam (try 0, if not works change to 1)
cap = cv2.VideoCapture(0)

# Check if camera opened
if not cap.isOpened():
    print("❌ Error: Cannot access webcam")
    sys.exit()

print("✅ Webcam started successfully")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    # Draw rectangle around faces
    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    # Show output
    cv2.imshow("Face Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()