from camerafunctions import start, imageloop




def main():
    picam = start()
    try:
        picam.start()
        imageloop(picam, 20)
    finally:
        picam.stop()
        picam.close()

if __name__ == "__main__":
    main()