# Bài mẫu thật cho nghe thử chuyển bài (#34)

Mỗi file là 20 giây ở giữa một bài của Free Music Archive, bộ fma_small (Defferrard và cộng sự, ISMIR 2017), https://github.com/mdeff/fma, đổi sang mono 22.050 Hz. Chỉ lấy bài có giấy phép cho phép chỉnh sửa (CC BY, CC BY-SA, CC0, public domain). BPM và tông Camelot trong `samples.json` là ước lượng từ audio (`src/audio/analyze.py`), năng lượng là hạng độ to trong các bài mẫu.

Tạo lại: `python -m src.audio.samples --out app/audio_samples` (cần mạng và gói soundfile).

| track_id (FMA) | Bài | Nghệ sĩ | Thể loại | Giấy phép |
| --- | --- | --- | --- | --- |
| 3832 | Bedoin Song | Lior | Folk | Attribution |
| 3833 | Track 01 | Lightning Bolt | Rock | Attribution |
| 4070 | Nuevos Ojos | Pistolera | International | Attribution |
| 6674 | Introduction: (Re)percussions | Jarrod Fowler | Experimental | Creative Commons Attribution |
| 7481 | Seeing You Out | BrokeMC | Hip-Hop | Attribution 3.0 United States |
| 11206 | Elles | Music Komite | Electronic | Creative Commons Attribution |
| 12179 | U Fine | Garmisch | Pop | Attribution-ShareAlike 3.0 International |
| 37119 | Dark Hallway | Lee Rosevere | Instrumental | Attribution 3.0 International |
