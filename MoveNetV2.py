import tensorflow as tf
import tensorflow_hub as hub
import cv2
import numpy as np
import pandas as pd
import csv


gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

model = hub.load('https://tfhub.dev/google/movenet/multipose/lightning/1')
movenet = model.signatures['serving_default']

EDGES = {
    (0, 1):'m',
    (0, 2):'m',
    (1, 3):'m',
    (2, 4):'m',
    (0, 5):'m',
    (0, 6):'m',
    (5, 7):'m',
    (7, 9): 'm',
    (6, 8): 'm',
    (8, 10): 'm',
    (0, 11): 'm',
    (0, 12): 'm',
    (11, 13): 'm',
    (13, 15): 'm',
    (12, 14): 'm',
    (14, 16): 'm'
}


def draw_connections(frame, keypoints, edges, confidence_threshold):
    y, x, c = frame.shape
    shaped = np.squeeze(np.multiply(keypoints, [y, x, 1]))

    for edge, color in edges.items():
        p1, p2 = edge
        y1, x1, c1 = shaped[p1]
        y2, x2, c2 = shaped[p2]

        if (c1 > confidence_threshold) & (c2 > confidence_threshold):
            cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)

def draw_keypoints(frame, keypoints, confidence_threshold):
    y, x, c = frame.shape
    shaped = np.squeeze(np.multiply(keypoints, [y, x, 1]))

    for kp in shaped:
        ky, kx, kp_conf = kp
        if kp_conf > confidence_threshold:
            cv2.circle(frame, (int(kx), int(ky)), 4, (0, 255, 0), -1)


def loop_through_people(frame, keypoints_with_scores, edges, confidence_threshold, file):
    for person in keypoints_with_scores:
        x = person.tolist()
        for i in x:
            file.writerow(i)
        #draw_connections(frame, person, edges, confidence_threshold)
        #draw_keypoints(frame, person, confidence_threshold)

    """cap = cv2.imread("People.jpg")
    if cap:
        img = cap.copy()
        img = tf.image.resize_with_pad(tf.expand_dims(img, axis=0), 192, 256)
        input_img = tf.cast(img, dtype=tf.int32)
        results = movenet(input_img)
        keypoints_with_scores = results['output_0'].numpy()[:,:,:51].reshape((6, 17, 3))

        loop_through_people(cap, keypoints_with_scores, EDGES, 0.3)
        cv2.imshow("Movenet Multipose", cap)"""
def process_images(file):
    frmtotal = 0
    points_file = open(f'results_{file}.csv', 'w')
    points_file.truncate()
    writer = csv.writer(points_file)
    writer.writerow(["Y-Coordinate", "X-Coordinate", "Confidence"])
    # saved = cv2.VideoWriter(f"Processed_{file}.mp4", cv2.VideoWriter_fourcc('m', 'p', '4', 'v'), 20.0, (960, 540))
    cap = cv2.VideoCapture(file)
    while cap.isOpened() and frmtotal < 60:
        try:
            ret, frame = cap.read()
            frmtotal += 1
            # print(frame.shape)
            frame = cv2.resize(frame, dsize=(960, 540), interpolation=cv2.INTER_CUBIC)
            img = frame.copy()
            img = tf.image.resize_with_pad(tf.expand_dims(img, axis=0), 288, 512)
            input_img = tf.cast(img, dtype=tf.int32)
            results = movenet(input_img)
            keypoints_with_scores = results['output_0'].numpy()[:, :, :51].reshape((6, 17, 3))

            loop_through_people(frame, keypoints_with_scores, EDGES, 0.25, writer)

            # saved.write(frame)

            # cv2.imshow("Movenet Multipose", frame)
            if cv2.waitKey(10) and 0xFF == ord('q'):
                break
        except:
            break

    if frmtotal < 60:
        for i in range(frmtotal-1, 60):
            for j in range(0, 102):
                writer.writerow([0, 0, 0])
    # print(frmtotal)
    #print(np.array(final_points).shape)
    points_file.close()
    cap.release()
    # saved.release()
    cv2.destroyAllWindows()
