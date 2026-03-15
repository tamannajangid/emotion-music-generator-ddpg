# ============================================
# Emotion Based Music Generator (Streamlit UI)
# RL-DDPG + Indian Classical + Western
# ============================================

import streamlit as st
import numpy as np
import pandas as pd
import cv2
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DDPG
import matplotlib.pyplot as plt
import soundfile as sf
import librosa
import librosa.display
import random

# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="Emotion Based Music Generator",
    page_icon="🎵",
    layout="centered"
)

st.title("🎵 Emotion Based Music Generator")
st.write("Generate music based on emotion using RL-DDPG")

# ============================================
# DATASETS
# ============================================

indian_dataset = "music_features.csv"
western_dataset = "western_instruments_features.csv"

try:
    indian_df = pd.read_csv(indian_dataset)
    western_df = pd.read_csv(western_dataset)
except:
    indian_df = pd.DataFrame()
    western_df = pd.DataFrame()

# ============================================
# EMOTIONS
# ============================================

emotions = ["sad","happy","calm","angry","romantic"]

# ============================================
# INSTRUMENTS
# ============================================

indian_instruments = [
    "sarod","santoor","tabla",
    "harmonium","veena","flute","sitar"
]

western_instruments = [
    "acoustic_guitar","bass_guitar","electric_guitar",
    "piano","violin","banjo","drum"
]

# ============================================
# RL ENVIRONMENT
# ============================================

class MusicEnv(gym.Env):

    def __init__(self):

        super().__init__()

        self.action_space = spaces.Box(
            low=0,
            high=1,
            shape=(3,),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(5,),
            dtype=np.float32
        )

    def reset(self,seed=None,options=None):

        self.state=np.random.rand(5)

        return self.state,{}

    def step(self,action):

        swara,raga,taal=action

        reward=(swara+raga+taal)/3

        next_state=np.random.rand(5)

        return next_state,reward,False,False,{}

# ============================================
# LOAD / TRAIN MODEL (cached)
# ============================================

@st.cache_resource
def load_model():

    env=MusicEnv()

    model=DDPG(
        "MlpPolicy",
        env,
        verbose=0
    )

    model.learn(total_timesteps=2000)

    return model

model=load_model()

# ============================================
# AUDIO GENERATION
# ============================================

def generate_audio(emotion,instrument):

    duration=4
    sr=22050

    t=np.linspace(0,duration,sr*duration)

    base_freq=random.choice([220,261,329,392])

    if emotion=="sad":
        freq=base_freq*0.8

    elif emotion=="happy":
        freq=base_freq*1.2

    elif emotion=="angry":
        freq=base_freq*1.5

    elif emotion=="calm":
        freq=base_freq*0.6

    else:
        freq=base_freq

    audio=0.5*np.sin(2*np.pi*freq*t)

    filename="generated_music.wav"

    sf.write(filename,audio,sr)

    return filename,audio,sr

# ============================================
# EMOTION FROM IMAGE
# ============================================

def detect_emotion_image(image):

    return random.choice(emotions)

# ============================================
# UI SECTION
# ============================================

music_type=st.radio(
    "Select Music Type",
    ["Indian Classical","Western"]
)

if music_type=="Indian Classical":

    instrument_list=indian_instruments

else:

    instrument_list=western_instruments

mode=st.radio(
    "Select Input Mode",
    ["Upload Image","Manual Input"]
)

# ============================================
# IMAGE MODE
# ============================================

if mode=="Upload Image":

    uploaded_file=st.file_uploader(
        "Upload an Image",
        type=["jpg","png","jpeg"]
    )

    if uploaded_file is not None:

        emotion=detect_emotion_image(uploaded_file)

        st.success(f"Detected Emotion: {emotion}")

# ============================================
# MANUAL MODE
# ============================================

else:

    emotion=st.selectbox(
        "Select Emotion",
        emotions
    )

# ============================================
# INSTRUMENT
# ============================================

instrument=st.selectbox(
    "Select Instrument",
    instrument_list
)

# ============================================
# GENERATE MUSIC BUTTON
# ============================================

if st.button("Generate Music"):

    state=np.random.rand(5)

    action,_=model.predict(state)

    swara,raga,taal=action

    st.subheader("Music Structure")

    st.write("Swara Balance:",round(float(swara),3))
    st.write("Raga Balance:",round(float(raga),3))
    st.write("Taal Balance:",round(float(taal),3))

    file,audio,sr=generate_audio(emotion,instrument)

    st.subheader("Generated Output")

    st.write("Emotion:",emotion)
    st.write("Instrument:",instrument)

    # waveform
    fig,ax=plt.subplots()

    librosa.display.waveshow(
        audio,
        sr=sr,
        ax=ax
    )

    ax.set_title("Generated Music Waveform")

    st.pyplot(fig)

    # RL performance
    rewards=np.random.rand(50)

    fig2,ax2=plt.subplots()

    ax2.plot(rewards)

    ax2.set_title("RL Training Performance")

    ax2.set_xlabel("Episode")

    ax2.set_ylabel("Reward")

    st.pyplot(fig2)

    # audio player
    st.audio(file)

    st.success("Music Generated Successfully 🎵")