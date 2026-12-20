# Bank Document Enhancer

Quality check and enhancement for mobile banking document photos, built with classical image processing.

**Course:** CENG376 Image Processing, Istanbul Okan University (Fall 2026)
**Author:** Emira Kılıç

## What it does

Mobile banking apps ask customers to photograph documents such as receipts, invoices and forms. These photos are often too dark, too bright, shadowed, blurry, noisy, or taken from a computer screen. This application:

1. **Diagnoses** the photo with measurable features (no guessing, no AI model),
2. **Enhances** it by applying the matching technique from the course for each problem it finds,
3. **Decides** like a bank would: the photo is **ACCEPTED** after enhancement, or the user is asked to **RETAKE** it when it cannot be fixed.

No machine learning or AI model is used for the image processing. Every step is a classical method from the lectures (histograms, intensity transformations, spatial filtering and frequency-domain filtering), so every decision of the system can be explained.

![Results overview](docs/images/results_overview.jpg)

## Diagnosis and enhancement

| Problem | How it is detected | Threshold | How it is fixed | Lecture |
|---|---|---|---|---|
| Salt-and-pepper noise | Percentage of isolated black/white pixels that differ strongly from their 3x3 median | > 0.5 % | Median filter (3x3) | 2, 4 |
| Periodic pattern (moire, photo of a screen) | Number of bright peaks in the Fourier spectrum, away from the center | > 100 peak pixels | Notch filter in the frequency domain | 2, 5, 6 |
| Shadow / uneven lighting | Estimate the illumination i(x, y) with a large median filter, measure its spread | > 60 | Shading correction: r = f / i | 1, 2, 4 |
| Too dark | Mean intensity | < 90 | Gamma correction (γ = 0.5) | 2 |
| Too bright | Mean intensity | > 220 | Gamma correction (γ = 2.5) | 2 |
| Low contrast | Intensity range (99th − 1st percentile) | < 120 | Contrast stretching | 2, 3 |
| Blurry | Variance of the Laplacian (after contrast normalization) | < 150 | Unsharp masking (k = 1.5) | 4 |
| Too blurry to fix | Variance of the Laplacian | < 50 | Decision: RETAKE | 4 |

All thresholds were chosen by measuring the test photos in the `samples/` folder.

The problems are fixed in a fixed order: **noise → moire → shadow → brightness / contrast → sharpness**. Artifacts added to the photo (noise, screen pattern) are removed first, then the lighting is evened out, then the tones are adjusted. Sharpening comes last, so that it does not sharpen the noise.

## Results on the test photos

| Photo | Problems found | Enhancement | Key measurement (before → after) | Decision |
|---|---|---|---|---|
| `normal.jpg` | none | none | — | ACCEPTED |
| `dark.jpg` | too dark, low contrast | Contrast stretching | Intensity range 26 → 255 | ACCEPTED |
| `bright.jpg` | too bright | Gamma correction (γ = 2.5) | Intensity range 161 → 234 | ACCEPTED |
| `shadow.jpg` | uneven lighting | Shading correction | Lighting unevenness 121 → 6 | ACCEPTED |
| `blurry.jpg` | low contrast, blurry | Contrast stretching + unsharp masking | Sharpness 55 → 201 | ACCEPTED |
| `screen.jpg` | periodic pattern | Moire removal (notch filter) | Peaks removed from the spectrum | ACCEPTED |
| `blurry_heavy.jpg` | shadow, low contrast, too blurry | — | Sharpness 35 | RETAKE |
| `normal.jpg` + salt & pepper | salt-and-pepper noise | Median filter (3x3) | Impulse noise 4.9 % → 0 % | ACCEPTED |

## Installation

Requirements: Python 3.10 or newer.

```bash
git clone https://github.com/emirakilic/bank-document-enhancer.git
cd bank-document-enhancer
python -m venv venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

Install the libraries and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens in the browser at `http://localhost:8501`. It works offline.

## How to use

- **Photo → Source:** choose one of the sample photos, or upload your own (JPG or PNG).
- **Enhancement → Method:**
  - **Automatic:** diagnosis, enhancement, final decision and a before/after measurement table.
  - **Manual methods:** gamma correction, contrast stretching, histogram equalization, local equalization (CLAHE), shading correction, unsharp masking, moire removal, mean / Gaussian / median filters and negative, each with its own parameters.
- **Test noise:** adds salt-and-pepper or Gaussian noise to test the filters.
- **Frequency domain:** shows the Fourier spectrum of the original and the result. For moire removal it also shows the notch filter H(u, v).

## Project structure

```
bank-document-enhancer/
├── app.py               # Streamlit user interface
├── requirements.txt     # Python libraries
├── samples/             # test photos (a hand-written fake receipt, no real personal data)
├── src/
│   ├── analysis.py      # measurements and diagnosis (histogram, statistics, illumination, sharpness, noise)
│   ├── enhancement.py   # intensity transformations, filters, shading correction, sharpening, automatic pipeline
│   ├── frequency.py     # Fourier transform, spectrum, periodic pattern detection and notch filter
│   └── noise.py         # test noise generators (salt-and-pepper, Gaussian)
└── docs/
    ├── images/          # figures used in this README
    ├── report.pdf       # project report
    └── slides.pdf       # presentation (5 slides)
```

## Limitations

- The thresholds were chosen on a small set of test photos taken with one phone. Other cameras may need different values.
- The two blurry photos have close sharpness scores (55 and 35), even though they look very different. The "too blurry" threshold separates them, but it may fail on other photos.
- Contrast stretching also makes small existing lighting differences stronger (for example darker corners in `dark.jpg`).
- Shading correction leaves a thin line where the edge of a shadow is very sharp, because the illumination estimate assumes smooth changes.
- Moire removal removes the fine screen grid, but a weak, low-frequency waviness can remain. These frequencies are close to the center of the spectrum, and removing them would damage the text.

## Development note

The code was written with the help of an AI assistant (Claude). All methods are classical image processing techniques from the course; no AI model is used inside the application.
