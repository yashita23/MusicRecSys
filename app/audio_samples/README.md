# Bài mẫu thật cho nghe thử chuyển bài (#34)

Nguồn: Free Music Archive. bộ fma_small (Defferrard và cộng sự. ISMIR 2017). https://github.com/mdeff/fma. Mỗi file là bản đã chỉnh sửa của bài gốc: lấy 20 giây ở giữa. đổi sang mono 22.050 Hz, WAV 16-bit; trong app còn được crossfade với một bài mẫu khác. Chỉ lấy bài có giấy phép cho phép chỉnh sửa (CC BY, CC BY-SA, CC0, public domain); bản chỉnh sửa giữ nguyên giấy phép của bài gốc (bài CC BY-SA vẫn là CC BY-SA).

BPM và tông Camelot trong `samples.json` là ước lượng từ audio (`src/audio/analyze.py`), có thể lệch gấp đôi hay một nửa nhịp; năng lượng là energy thay thế: hạng phần trăm độ to (RMS) trong các bài mẫu, không cùng nghĩa với energy của Spotify.

Tạo lại: `python -m src.audio.samples --out app/audio_samples` (cần mạng và gói soundfile).

| track_id (FMA) | Bài | Nghệ sĩ | Thể loại | Giấy phép |
| --- | --- | --- | --- | --- |
| 3832 | [Bedoin Song](http://freemusicarchive.org/music/Lior/Live_at_WFMU_on_Irene_Trudels_show_10272008/Bedoin_Song) | Lior | Folk | [Attribution](http://creativecommons.org/licenses/by/4.0/) |
| 3833 | [Track 01](http://freemusicarchive.org/music/Lightning_Bolt/Live_at_WFMU_on_Brian_Turners_Show_on_2272001/Track_01) | Lightning Bolt | Rock | [Attribution](http://creativecommons.org/licenses/by/4.0/) |
| 4070 | [Nuevos Ojos](http://freemusicarchive.org/music/Pistolera/Pistolera_Live_at_Barbes_on_Rob_Weisbergs_Show_5172008/Nuevos_Ojos) | Pistolera | International | [Attribution](http://creativecommons.org/licenses/by/4.0/) |
| 6674 | [Introduction: (Re)percussions](http://freemusicarchive.org/music/Jarrod_Fowler/Percussion_As_Percussion/Introduction_Repercussions) | Jarrod Fowler | Experimental | [Creative Commons Attribution](http://creativecommons.org/licenses/by/3.0/) |
| 7481 | [Seeing You Out](http://freemusicarchive.org/music/BrokeMC/Seeing_Things/Seeing_You_Out) | BrokeMC | Hip-Hop | [Attribution 3.0 United States](http://creativecommons.org/licenses/by/3.0/us/) |
| 11206 | [Elles](http://freemusicarchive.org/music/Music_Komite/netBloc_Vol_20_music_to_accompany_the_world_traveller/Elles) | Music Komite | Electronic | [Creative Commons Attribution](http://creativecommons.org/licenses/by/3.0/) |
| 12179 | [U Fine](http://freemusicarchive.org/music/Garmisch/netBloc_Vol_19_Doctorin_Ur_Tastz/U_Fine) | Garmisch | Pop | [Attribution-ShareAlike 3.0 International](http://creativecommons.org/licenses/by-sa/3.0/) |
| 37119 | [Dark Hallway](http://freemusicarchive.org/music/Lee_Rosevere/Calling_All_Fiends/09_-_lee_rosevere_-_dark_hallway_192kb) | Lee Rosevere | Instrumental | [Attribution 3.0 International](http://creativecommons.org/licenses/by/3.0/) |
