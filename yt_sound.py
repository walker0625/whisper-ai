from faster_whisper import WhisperModel

model = WhisperModel("small")

segments, info = model.transcribe("./video/test.mp4", language="ko")

# SRT 자막 파일 생성
with open("output.srt", "w", encoding="utf-8") as f:
    for i, seg in enumerate(segments, start=1):
        start = f"{int(seg.start//3600):02}:{int((seg.start%3600)//60):02}:{int(seg.start%60):02},{int((seg.start*1000)%1000):03}"
        end = f"{int(seg.end//3600):02}:{int((seg.end%3600)//60):02}:{int(seg.end%60):02},{int((seg.end*1000)%1000):03}"
        f.write(f"{i}\n{start} --> {end}\n{seg.text}\n\n")