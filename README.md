# deepcut-rainsnow
Code for DeepCut rain–snow partitioning with monotonic thresholds  

## Description
DeepCut-rainsnow is a neural network framework for precipitation phase prediction.  
It jointly learns **adaptive temperature thresholds** (dew point, wet-bulb, air) and a classifier,  
ensuring physically consistent monotonic ordering while achieving high predictive skill.  

## Installation
Clone the repository and install the required dependencies:

git clone https://github.com/Mahamoussa321/deepcut-rainsnow.git  
cd deepcut-rainsnow  
pip install -r requirements.txt  

## Usage
To train the DeepCut model, run:

python scripts/train_variants.py  

## Project Structure
deepcut-rainsnow/
│── configs/ – Configuration files
│── data/ – Input datasets (ignored in git)
│── docs/ – Documentation
│── models/ – Saved model definitions
│── outputs/ – Model outputs (ignored in git)
│── results/ – Processed results / summaries
│ └── figures/ – Publication PNGs (tracked)
│── R/
│ └── scripts/
│ └── analysis_koppen_thresholds.R – Generates figures
│── scripts/ – Training/evaluation (Python)
│ └── train_variants.py
│── LICENSE – License file
│── README.md – Project documentation
│── requirements.txt – Python dependencies 

## Requirements
- Python 3.9+  
- TensorFlow / Keras  
- NumPy  
- Pandas  
- Matplotlib  
- scikit-learn  

(See `requirements.txt` for the full list of dependencies.)
*Optional for figures*: R (4.x) with packages: `tidyverse`, `terra`, `sf`, `tidyterra`, `rnaturalearth`, `scico`, `viridis`, `ggtext`, `patchwork`, `units`.

## Citation
If you use this code in your research, please cite:

Moussa, M. et al. (2025). *DeepCut: Adaptive Temperature-Threshold Neural Networks for Precipitation Phase Prediction*.  

## License
This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.  

## Acknowledgments
This project was developed as part of research at **Utah State University**,  
with guidance from Dr. Yan Sun and collaborators.  
