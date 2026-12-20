cd /
cd data/ugrad/yermakoa/RSNABreastCancerDetection
<!-- run the training technique 3 from src -->
cd src

source myenv/bin/activate

python src/main.py

python technique_3/train_model.py \
    --model vit \
    --epochs 40 \
    --learning_rate 1e-3 \
    --learning_rate_p 5e-4 \
    --batch_size 32 \
    --output_prefix ... \
    --cosine \
    --device cuda:0 \
    --no_use_patch


python technique_3/train_model.py \
    --model resnet50 \
    --epochs 40 \
    --learning_rate 1e-3 \
    --learning_rate_p 5e-4 \
    --batch_size 32 \
    --output_prefix ... \
    --cosine \
    --device cuda:0 \
    --no_use_patch


<!-- installing python libraries -->
<!-- NOTE: CHANGE USERNAME IN THE PATH -->
pip install --target=/data/ugrad/yermakoa/Alex-PNG/myenv/lib python_package_name
export PYTHONPATH=/data/ugrad/yermakoa/Alex-PNG/myenv/lib:$PYTHONPATH

<!-- if opened through the classic terminal (not needed if using the Remote SSH VSCode extension-->
ulimit -f unlimited
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
<!-- export NUM_WORKERS=0 -->


pip install notebook

ssh -L 8888:localhost:8888 yermakoa@gallium-01.cs.umanitoba.ca

tmux new -s jupyter


myenv/bin/jupyter notebook --no-browser --port=8888

export JUPYTER_RUNTIME_DIR=/data/ugrad/yermakoa/.local/share/jupyter/runtime



salloc --gres=gpu:h100:1 --cpus-per-task=12 --mem=90G --time=7:00:00