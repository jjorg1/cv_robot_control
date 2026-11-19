import time
from picamera2 import Picamera2, Preview
import os, os.path

def filestart():
    training_dir = os.path.join(os.path.dirname(__file__), 'training_data1/images')
    numbers = []
    for name in os.listdir(training_dir):
        if name.startswith('image_') and name.endswith('.jpg'):
            number = name[6:-4]
            if number.isdigit():
                numbers.append(int(number))
    return max(numbers, default=-1) + 1

def start():
    picam = Picamera2()

    config = picam.create_preview_configuration()
    picam.configure(config)
    return picam

def preview(picam, duration):
    picam.start_preview(Preview.QTGL)
    picam.start()
    try:
        time.sleep(duration)
    finally:
        picam.stop_preview()



def imageloop(picam, quantity):
    init_file_number = filestart()
    training_dir = os.path.join(os.path.dirname(__file__), 'training_data1/images')
    for i in range(quantity):
        
        filename = "image_" + str(init_file_number) + ".jpg"
        inp = input("Press enter to take " + filename)
        if inp == "":

            picam.capture_file(os.path.join(training_dir, filename))
            init_file_number += 1
            print(f"Captured {filename}")
        elif inp == "q":
            return

    return