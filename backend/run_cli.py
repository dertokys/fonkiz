from app.pipelines.run import process_file

if __name__ == "__main__":
    r = process_file(r"D:\Fonkiz\backend\data\in\track.mp3", bpm=None)
    print(r["output_audio"])
    print(r.get("analysis"))
    print(r["transcript"]["text"])