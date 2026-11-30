# data/

Metadata only (no videos): copy the CSV files of the data package here.

```
data/
  checked100/wlasl100_ok.csv
  checked300/wlasl300_ok.csv
  checked1000/wlasl1000_ok.csv
  checked2000/wlasl2000_ok.csv
  label_map.csv
```

Source: WLASL (https://github.com/dxli94/WLASL, v0.3), **C-UDA license: academic and computational use
only, no commercial use**. Each row has the word, the video link, the signer box (`x1,y1,x2,y2`), the frame
range, the source, the signer id and the official split. The scripts download each video, extract the
keypoints and delete the video again.
