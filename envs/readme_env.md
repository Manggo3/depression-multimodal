四个模态四个环境
conda create -n face_env python=3.9 -y
conda activate face_env
pip install deepface==0.0.99 retina-face==0.0.17 tensorflow==2.10.1 numpy==1.23.5 protobuf==3.20.3 opencv-python==4.8.1.78
python -c "from deepface import DeepFace; print('face ok')"

conda create -n pose_env python=3.9 -y
conda activate pose_env
pip install mediapipe==0.10.14 numpy==1.26.4 protobuf==4.25.3 opencv-python==4.9.0.80
python -c "import mediapipe as mp; p=mp.solutions.pose.Pose(); print('pose ok'); p.close()"

conda create -n text_env python=3.9 -y
conda activate text_env
pip install torch transformers datasets sentencepiece accelerate
python -c "from transformers import pipeline; print('text ok')"

conda create -n audio_env python=3.9 -y
conda activate audio_env
pip install torch torchaudio transformers soundfile librosa funasr
python -c "import torchaudio, transformers; print('audio ok')"

导出环境（便于迁移）
conda env export -n face_env > envs/face_env.yml
conda env export -n pose_env > envs/pose_env.yml
conda env export -n text_env > envs/text_env.yml
conda env export -n audio_env > envs/audio_env.yml
或者
conda env export -n face_env > D:\LQ\pythonProject\抑郁症项目\envs\face_env.yml
conda env export -n pose_env > D:\LQ\pythonProject\抑郁症项目\envs\pose_env.yml
conda env export -n text_env > D:\LQ\pythonProject\抑郁症项目\envs\text_env.yml
conda env export -n audio_env > D:\LQ\pythonProject\抑郁症项目\envs\audio_env.yml

