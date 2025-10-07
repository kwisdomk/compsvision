import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

# === Step 1: Load images ===
img1 = cv2.imread('img1.jpg', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('img2.jpg', cv2.IMREAD_GRAYSCALE)

if img1 is None or img2 is None:
    print("❌ Error: One or both images not found. Check filenames and path.")
    exit()

# === Step 2: Initialize SIFT detector ===
sift = cv2.SIFT_create()

# Detect keypoints and compute descriptors
kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)

print(f"Detected {len(kp1)} keypoints in Image 1 and {len(kp2)} in Image 2")

# === Step 3: Brute Force Matching ===
start_bf = time.time()

bf = cv2.BFMatcher()
matches_bf = bf.knnMatch(des1, des2, k=2)

good_bf = []
for m, n in matches_bf:
    if m.distance < 0.75 * n.distance:
        good_bf.append([m])

end_bf = time.time()
bf_time = end_bf - start_bf

# === Step 4: FLANN Matching ===
start_flann = time.time()

FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=50)

flann = cv2.FlannBasedMatcher(index_params, search_params)
matches_flann = flann.knnMatch(des1, des2, k=2)

good_flann = []
for m, n in matches_flann:
    if m.distance < 0.75 * n.distance:
        good_flann.append([m])

end_flann = time.time()
flann_time = end_flann - start_flann

# === Step 5: Draw and Compare ===
img_bf = cv2.drawMatchesKnn(img1, kp1, img2, kp2, good_bf, None, flags=2)
img_flann = cv2.drawMatchesKnn(img1, kp1, img2, kp2, good_flann, None, flags=2)

plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
plt.imshow(img_bf)
plt.title(f'Brute Force ({len(good_bf)} matches, {bf_time:.2f}s)')

plt.subplot(1,2,2)
plt.imshow(img_flann)
plt.title(f'FLANN ({len(good_flann)} matches, {flann_time:.2f}s)')
plt.show()

# === Step 6: Plot Time Comparison ===
methods = ['Brute Force', 'FLANN']
times = [bf_time, flann_time]

plt.bar(methods, times, color=['blue', 'green'])
plt.ylabel('Matching Time (seconds)')
plt.title('SIFT Matching Time Comparison')
plt.show()

# === Step 7: Print Summary ===
print("\n===== Comparison Summary =====")
print(f"Brute Force: {len(good_bf)} good matches, {bf_time:.4f} seconds")
print(f"FLANN:       {len(good_flann)} good matches, {flann_time:.4f} seconds")
print("==============================")


import matplotlib.pyplot as plt

methods = ['Brute Force', 'FLANN']
times = [bf_time, flann_time]  # replace with your timing variables
matches = [len(matches_bf), len(matches_flann)]

plt.figure(figsize=(10,4))

# Time comparison
plt.subplot(1, 2, 1)
plt.bar(methods, times, color=['skyblue', 'orange'])
plt.title('Matching Time Comparison')
plt.ylabel('Time (seconds)')

# Match count comparison
plt.subplot(1, 2, 2)
plt.bar(methods, matches, color=['lightgreen', 'salmon'])
plt.title('Number of Matches')
plt.ylabel('Count')

plt.tight_layout()
plt.show()
