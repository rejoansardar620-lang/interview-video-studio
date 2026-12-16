"""
AGENT 04 — Dialogue, Lip-Sync & Educational Accuracy Module (V3.0 Studio)
=========================================================================
Reusable audio-to-frame speech activity analysis, thinking-pause detection,
speech-burst subtitle alignment, and verified Q1-Q15 manifest export.

Features:
- Per-frame (24 fps) boolean speech-activity mask + smoothed RMS energy envelope
- Accurate separation of active speech bursts vs. thinking pauses (> 0.35s silence)
- Burst-aligned subtitle segmentation (eliminates naive uniform drift across pauses)
- Full 15-question (60-clip) audio manifest verification and JSON export
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import wave
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Canonical V3.0 Studio Paths
# ---------------------------------------------------------------------------
BASE_DIR = "."
TOOL_GEN_DIR = os.path.join(BASE_DIR, "user_uploaded_files/ttl=63d/tool_generated")
INTERVIEW_DOC_DIR = os.path.join(
    BASE_DIR, "artifacts/file_generation/ttl=63d/intermediate/interview_doc"
)
SPLIT_WAV_DIR = os.path.join(INTERVIEW_DOC_DIR, "split_wavs")
BASELINE_MP4 = os.path.join(
    BASE_DIR, "artifacts/file_generation/ttl=63d/output/interview_final_human_feel.mp4"
)
V3_STUDIO_DIR = os.path.join(
    BASE_DIR, "artifacts/file_generation/ttl=63d/intermediate/v3_studio"
)
DEFAULT_MANIFEST_PATH = os.path.join(
    V3_STUDIO_DIR, "audio/dialogue_sync_manifest.json"
)

DEFAULT_FPS = 24
DEFAULT_MIN_PAUSE_SEC = 0.35
DEFAULT_MIN_SPEECH_SEC = 0.12
DEFAULT_RMS_THRESHOLD = 0.016


# ---------------------------------------------------------------------------
# Baseline Intro Metadata (BUG-001 & BUG-002 Reference)
# ---------------------------------------------------------------------------
BASELINE_INTRO = {
    "source_mp4": BASELINE_MP4,
    "time_range": (0.00, 11.15),
    "transcript": (
        "I am from the interview room, and in this video, I'm going to go and "
        "undertake a job interview. So I'm going to walk through that door, sit "
        "down, and the interviewer is going to ask me about 20 questions. "
        "Let's see how I get on."
    ),
    "bugs": [
        {
            "id": "BUG-001",
            "severity": "HIGH",
            "excerpt": "I am from the interview room, and in this video, I'm going to go and undertake a job interview.",
            "issue": (
                "Awkward, ungrammatical opening ('I am from the interview room' instead of "
                "'I'm right outside the interview room') and stilted phrasing ('go and undertake a job interview')."
            ),
            "recommended_fix": (
                "I'm right outside the interview room, and in this video, I'm going to walk in "
                "for a real-style job interview. The interviewer is going to ask me 15 essential "
                "questions—and we'll break down how to answer every single one. Let's see how I get on."
            ),
        },
        {
            "id": "BUG-002",
            "severity": "CRITICAL",
            "excerpt": "the interviewer is going to ask me about 20 questions.",
            "issue": (
                "Factual & audio-visual mismatch: intro audio states '20 questions', "
                "while the documentary contains exactly 15 questions and the on-screen title "
                "badge reads 'INTERVIEW DECODED // 15 QUESTIONS'."
            ),
            "recommended_fix": "Re-record intro with Puck voice specifying '15 essential questions' (or '15 questions').",
        },
    ],
}


# ---------------------------------------------------------------------------
# Complete Canonical Q1-Q15 Catalog (4 Acts per Question)
# ---------------------------------------------------------------------------
QUESTIONS_CATALOG: List[Dict[str, Any]] = [
    {
        "q": 1,
        "title": "TELL ME ABOUT YOURSELF",
        "act1_range": (11.15, 12.80),
        "act1_text": "Tell me about yourself.",
        "act2_wav": os.path.join(TOOL_GEN_DIR, "doc_q1_narrator_puck.wav"),
        "act2_text": (
            'When an interviewer says, "Tell me about yourself," they are not asking for your entire life story. '
            "They want a crisp, 60-second pitch that connects your background directly to this role. "
            "Follow a simple three-part structure. Start with your current foundation — your degree and core technical skills. "
            "Then back it up with real proof, like a standout project and measurable internship impact. "
            "Finally, connect the dots to the future. Show why you want this exact Software Engineer role, "
            "and how you plan to contribute from day one. Keep it confident, structured, and under one minute. "
            "Now, let's take an example."
        ),
        "act3_wav": os.path.join(TOOL_GEN_DIR, "doc_q1_candidate_thinking_puck.wav"),
        "act3_text": (
            "Sure. So, I recently graduated with a degree in Computer Science, where I built a strong foundation "
            "in programming, data structures, and full-stack web development. During my final year, I built a web "
            "application that helps students organize study schedules and track deadlines. And, uh, I also completed "
            "a three-month internship where I fixed bugs and improved page load times on an internal dashboard. "
            "Now, I'm looking to start my career as an entry-level Software Engineer, where I can write clean, "
            "reliable code and learn from an experienced engineering team."
        ),
        "act4_wav": os.path.join(TOOL_GEN_DIR, "doc_q1_feedback_kore.wav"),
        "act4_text": (
            "That was a really strong answer. You opened clearly with your Computer Science background, "
            "proved your skills with both your study-schedule app and your internship performance improvements, "
            "and tied everything directly to this Software Engineer role. Great pacing, confident tone, and zero fluff."
        ),
    },
    {
        "q": 2,
        "title": "GREATEST STRENGTHS",
        "act1_range": (40.50, 42.45),
        "act1_text": "What are your greatest strengths?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q02.wav"),
        "act2_text": (
            "Never just list generic adjectives like hardworking. Pick two real strengths, prove them with a real bug "
            "you solved, and connect them to the job. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q02.wav"),
        "act3_text": (
            "My biggest strengths are problem-solving and attention to detail. During my final-year group project, "
            "our backend API kept crashing under heavy testing just two days before submission. I went through the logs "
            "step by step, found a memory leak in how we handled database connections, and fixed it before our demo. "
            "I enjoy digging into tricky bugs and making sure my work is thorough before I hand it off."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q02.wav"),
        "act4_text": (
            "Excellent answer. Backing up your strengths with a real database memory leak fix makes your claim "
            "immediately believable."
        ),
    },
    {
        "q": 3,
        "title": "BIGGEST WEAKNESS",
        "act1_range": (64.00, 65.95),
        "act1_text": "What is your biggest weakness?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q03.wav"),
        "act2_text": (
            "Skip fake weaknesses like working too hard. Share one honest past struggle, then spend most of your answer "
            "explaining the concrete system you built to fix it. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q03.wav"),
        "act3_text": (
            "Earlier in college, I used to spend too much time trying to solve a bug completely on my own because I "
            "didn't want to bother anyone, which sometimes slowed me down on simple issues. Over the past year, I've set "
            "a clear rule for myself: if I'm stuck for more than 30 minutes after reading the documentation and testing "
            "ideas, I ask a teammate for a quick pointer and share everything I've already tried. It has made me much "
            "faster and a better collaborator."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q03.wav"),
        "act4_text": (
            "Very honest and mature. Sharing a real habit and pairing it with a clear 30-minute rule shows genuine "
            "self-awareness."
        ),
    },
    {
        "q": 4,
        "title": "WHY THIS ROLE?",
        "act1_range": (89.10, 91.15),
        "act1_text": "Why are you interested in this role?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q04.wav"),
        "act2_text": (
            "Do not say you just need a job. Connect what you genuinely enjoy building directly to the specific tech "
            "stack and growth opportunities in the role. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q04.wav"),
        "act3_text": (
            "This Software Engineer role combines two things I genuinely enjoy: building practical features that people "
            "use every day, and collaborating with a team to solve technical challenges. Reading the job description, "
            "I was especially excited about the chance to work across both the frontend and backend while learning modern "
            "deployment practices. It matches the exact career path I want to build."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q04.wav"),
        "act4_text": (
            "Great alignment. Connecting your passion for full-stack work directly to our job description proves this "
            "isn't a generic application."
        ),
    },
    {
        "q": 5,
        "title": "COMPANY RESEARCH",
        "act1_range": (113.20, 115.05),
        "act1_text": "What do you know about our company?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q05.wav"),
        "act2_text": (
            "Show you actually did your homework. Mention what the company builds, one recent product update you noticed, "
            "and why their engineering culture excites you. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q05.wav"),
        "act3_text": (
            "I know your company builds scalable software products that help businesses automate their daily workflows, "
            "and that you have grown steadily by focusing heavily on reliability and customer experience. I also read "
            "about your recent product update that simplified onboarding for new users, and I'd love to start my career "
            "at a company where engineering directly drives meaningful improvements for customers."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q05.wav"),
        "act4_text": (
            "Impressive preparation. Referencing our recent onboarding update shows you genuinely researched our product "
            "and engineering impact."
        ),
    },
    {
        "q": 6,
        "title": "WHY HIRE YOU?",
        "act1_range": (137.30, 139.05),
        "act1_text": "Why should we hire you?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q06.wav"),
        "act2_text": (
            "Frame this around value, not desperation. Highlight your core fundamentals, ownership mindset, and fast "
            "learning curve so the hiring manager sees low risk and high upside. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q06.wav"),
        "act3_text": (
            "Even though I'm early in my career, I bring solid programming fundamentals, hands-on project experience, "
            "and the ability to pick up new frameworks quickly. I don't just wait for someone to hand me step-by-step "
            "instructions. I take ownership of my tasks, test my own code carefully, and communicate clearly if I spot "
            "an issue. You'll get someone who is dependable, coachable, and genuinely excited to grow with this team."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q06.wav"),
        "act4_text": (
            "Confident without sounding arrogant. Highlighting ownership, testing discipline, and coachability is "
            "exactly what hiring managers look for."
        ),
    },
    {
        "q": 7,
        "title": "STRESS & PRESSURE",
        "act1_range": (162.35, 164.75),
        "act1_text": "How do you handle stress and pressure?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q07.wav"),
        "act2_text": (
            "Never claim you never feel stressed. Walk through your repeatable calm-down process, then back it up with "
            "a real tight deadline you beat. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q07.wav"),
        "act3_text": (
            "When a tight deadline hits, I pause for a few minutes and write down every remaining task in order of "
            "urgency. Breaking a stressful problem into small, concrete steps immediately lowers the pressure. During my "
            "final semester, when I had exams and a live project demo in the same week, mapping out small daily "
            "checklists helped me finish my code two days early without panicking."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q07.wav"),
        "act4_text": (
            "Very reassuring. Giving a clear step-by-step prioritization habit plus a real exam-week example proves you "
            "stay calm under pressure."
        ),
    },
    {
        "q": 8,
        "title": "TEAM VS. SOLO WORK",
        "act1_range": (186.00, 189.05),
        "act1_text": "Do you prefer working independently or in a team?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q08.wav"),
        "act2_text": (
            "Avoid choosing only one extreme. Show you thrive in collaborative planning and code reviews, while also "
            "owning independent execution with clear updates. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q08.wav"),
        "act3_text": (
            "I enjoy a balance of both. I like working with a team during the planning phase to brainstorm solutions, "
            "review each other's code, and learn from different perspectives. Once we agree on the plan and divide the "
            "features, I'm very comfortable putting my head down, writing and testing my code independently, and sharing "
            "regular updates so everyone stays aligned."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q08.wav"),
        "act4_text": (
            "Well-balanced response. Showing you collaborate well during planning and execute reliably on your own fits "
            "modern engineering teams perfectly."
        ),
    },
    {
        "q": 9,
        "title": "HOW OTHERS SEE YOU",
        "act1_range": (213.60, 217.35),
        "act1_text": "How would your teachers, friends, or former colleagues describe you?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q09.wav"),
        "act2_text": (
            "Do not brag blindly. Share two grounded traits others actually see in you, then prove them with a quick "
            "real-world example from team projects. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q09.wav"),
        "act3_text": (
            "They would probably describe me as dependable and calm under pressure. In college group projects, I was "
            "usually the person people counted on to keep our code repository organized, catch small mistakes before a "
            "presentation, and stay focused when something broke at the last minute."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q09.wav"),
        "act4_text": (
            "Grounded and credible. Linking dependability to keeping the repository organized and catching last-minute "
            "bugs paints a vivid picture."
        ),
    },
    {
        "q": 10,
        "title": "WHAT MOTIVATES YOU?",
        "act1_range": (229.90, 232.30),
        "act1_text": "What motivates you to do your best work?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q10.wav"),
        "act2_text": (
            "Skip generic answers like money alone. Tie your motivation directly to solving real user problems and the "
            "satisfaction of mastering tough engineering challenges. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q10.wav"),
        "act3_text": (
            "I'm motivated by seeing something I built work smoothly and solve a real problem for someone. I also get a "
            "lot of energy from learning. Figuring out a tough technical concept or fixing a bug that stumped me for "
            "hours is one of the most rewarding feelings in software development."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q10.wav"),
        "act4_text": (
            "Authentic motivation. Tying your drive to user impact and tough technical problem-solving signals strong "
            "long-term engineering passion."
        ),
    },
    {
        "q": 11,
        "title": "OVERCOMING A CHALLENGE",
        "act1_range": (249.70, 253.25),
        "act1_text": "Tell me about a challenge you faced and how you overcame it.",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q11.wav"),
        "act2_text": (
            "Use the classic situation, action, and result framework. Briefly state the crisis, highlight how you "
            "stepped up to organize the team, and end with the winning outcome. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q11.wav"),
        "act3_text": (
            "During my final-year software project, our teammate responsible for the user login system fell sick four "
            "days before our final presentation, leaving that entire module unfinished. I volunteered to take over the "
            "remaining authentication features, divided the smaller interface tweaks among the rest of the team, and "
            "set up quick 15-minute evening check-ins to track progress. We integrated everything cleanly, submitted on "
            "time, and earned top marks for reliability during the live demo."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q11.wav"),
        "act4_text": (
            "Textbook leadership under pressure. You stepped up quickly, coordinated the team with daily check-ins, and "
            "delivered a reliable demo on time."
        ),
    },
    {
        "q": 12,
        "title": "OWNING A MISTAKE",
        "act1_range": (279.60, 282.90),
        "act1_text": "Tell me about a time you made a mistake. How did you fix it?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q12.wav"),
        "act2_text": (
            "Never blame others or hide errors. Own the mistake immediately, show how you fixed it fast, and explain "
            "the new habit that prevents it from happening again. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q12.wav"),
        "act3_text": (
            "During my internship, I pushed a small styling change to our shared testing branch without running the full "
            "test suite first, and it accidentally broke the layout on mobile screens. As soon as I noticed, I let my "
            "team lead know right away instead of trying to quietly hide it, reverted the commit to restore the build, "
            "and fixed the responsive layout properly. Since then, I always run all local checks and test multiple "
            "screen sizes before opening a pull request."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q12.wav"),
        "act4_text": (
            "That takes real integrity. Owning the broken build immediately, reverting fast, and adding a permanent "
            "checklist shows strong engineering maturity."
        ),
    },
    {
        "q": 13,
        "title": "TEAM DISAGREEMENT",
        "act1_range": (306.80, 310.45),
        "act1_text": "Describe a time you had a disagreement with a teammate or peer.",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q13.wav"),
        "act2_text": (
            "Keep emotion out of technical debates. Show how you shifted the disagreement from personal opinions to "
            "objective requirements so the whole team aligned on the best choice. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q13.wav"),
        "act3_text": (
            "On a college web project, a teammate and I disagreed on which database to use. He wanted a NoSQL database "
            "because it felt faster to set up, while I preferred a relational database because our data had strict "
            "relationships. Instead of arguing over personal preferences, I suggested we write down our core queries "
            "and compare how each option would handle them over time. Looking at the requirements objectively made it "
            "clear that a relational database would prevent bugs later, and he agreed once he saw the comparison."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q13.wav"),
        "act4_text": (
            "Smart conflict resolution. Turning a database debate into an objective query comparison kept the "
            "discussion constructive and respectful."
        ),
    },
    {
        "q": 14,
        "title": "PROUDEST ACHIEVEMENT",
        "act1_range": (337.15, 339.75),
        "act1_text": "Tell me about an achievement you are most proud of.",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q14.wav"),
        "act2_text": (
            "Pick a project that proves grit and initiative. Emphasize what you learned from scratch, the effort you "
            "invested, and the real users who benefited from your work. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q14.wav"),
        "act3_text": (
            "I'm most proud of building a full-stack task management web application completely from scratch during my "
            "summer break. I started with almost no experience in backend APIs or deployment, spent six weeks reading "
            "documentation, building features step by step, and debugging errors on my own, and launched a live app that "
            "over fifty classmates used to track their semester assignments. It proved to me that I can learn unfamiliar "
            "technologies and ship a real product through consistent effort."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q14.wav"),
        "act4_text": (
            "Inspiring initiative. Learning backend APIs from scratch and shipping a live app used by fifty classmates "
            "proves real self-driven execution."
        ),
    },
    {
        "q": 15,
        "title": "PRIORITIZING DEADLINES",
        "act1_range": (366.30, 369.95),
        "act1_text": "How do you prioritize tasks when you have multiple deadlines?",
        "act2_wav": os.path.join(SPLIT_WAV_DIR, "act2_q15.wav"),
        "act2_text": (
            "Show a structured decision system. Explain how you rank blockers and deadlines by urgency and impact, and "
            "always communicate early when two priorities clash. Now, let's take an example."
        ),
        "act3_wav": os.path.join(SPLIT_WAV_DIR, "act3_q15.wav"),
        "act3_text": (
            "I prioritize by combining urgency and impact. I handle anything that is blocking another teammate or has "
            "the closest deadline first, then schedule focused blocks on my calendar for deeper coding work. If two "
            "urgent tasks genuinely clash, I flag it early to my manager so we can agree on which one should ship first "
            "rather than guessing and missing a deadline."
        ),
        "act4_wav": os.path.join(SPLIT_WAV_DIR, "act4_q15.wav"),
        "act4_text": (
            "Clear and practical. Combining urgency, team blockers, and early communication with your manager is the "
            "gold standard for handling competing deadlines."
        ),
    },
]


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class SpeechAnalysis:
    source_path: str
    fps: int
    sample_rate: int
    channels: int
    duration_sec: float
    n_frames: int
    rms_threshold_used: float
    min_pause_sec: float
    min_speech_sec: float
    rms: np.ndarray                 # shape (n_frames,), float32
    rms_smooth: np.ndarray          # shape (n_frames,), float32
    speech_mask: np.ndarray         # shape (n_frames,), bool (True=speaking, False=pause/silence)
    speech_intervals: List[Tuple[float, float]]
    pause_intervals: List[Tuple[float, float]]
    leading_silence_sec: float
    trailing_silence_sec: float
    active_speech_sec: float
    internal_pause_sec: float
    speech_ratio: float
    peak_dbfs: float
    rms_dbfs: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "fps": self.fps,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_sec": round(self.duration_sec, 4),
            "n_frames": self.n_frames,
            "rms_threshold_used": round(self.rms_threshold_used, 5),
            "min_pause_sec": self.min_pause_sec,
            "speech_burst_count": len(self.speech_intervals),
            "pause_count": len(self.pause_intervals),
            "leading_silence_sec": round(self.leading_silence_sec, 3),
            "trailing_silence_sec": round(self.trailing_silence_sec, 3),
            "active_speech_sec": round(self.active_speech_sec, 3),
            "internal_pause_sec": round(self.internal_pause_sec, 3),
            "speech_ratio": round(self.speech_ratio, 4),
            "peak_dbfs": round(self.peak_dbfs, 2),
            "rms_dbfs": round(self.rms_dbfs, 2),
            "speech_intervals": [[round(s, 3), round(e, 3)] for s, e in self.speech_intervals],
            "pause_intervals": [[round(s, 3), round(e, 3)] for s, e in self.pause_intervals],
        }


@dataclass
class SubtitleCue:
    start: float
    end: float
    text: str
    burst_idx: int = -1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "burst_idx": self.burst_idx,
        }


# ---------------------------------------------------------------------------
# Audio Loading Helpers
# ---------------------------------------------------------------------------
def load_wav_mono(wav_path: str) -> Tuple[np.ndarray, int, int, float]:
    """Load PCM WAV file into float32 mono array normalized to [-1.0, 1.0]."""
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width ({sampwidth} bytes) in {wav_path}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    duration_sec = len(data) / float(sr) if sr > 0 else 0.0
    return data, sr, channels, duration_sec


def extract_mp4_audio_segment(
    mp4_path: str,
    start_sec: float,
    end_sec: float,
    target_sr: int = 24000,
) -> Tuple[np.ndarray, int, int, float]:
    """Extract a mono float32 PCM audio slice from an MP4 file without temp files."""
    if not os.path.isfile(mp4_path):
        raise FileNotFoundError(f"MP4 file not found: {mp4_path}")
    dur = max(0.05, end_sec - start_sec)
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{dur:.3f}",
        "-i", mp4_path,
        "-vn",
        "-ac", "1",
        "-ar", str(target_sr),
        "-f", "s16le",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return data, target_sr, 1, len(data) / float(target_sr)


# ---------------------------------------------------------------------------
# Per-Frame Speech Activity & Thinking-Pause Detection
# ---------------------------------------------------------------------------
def _smooth_rms(rms: np.ndarray, smooth_frames: int) -> np.ndarray:
    """Zero-phase triangular smoothing kernel over per-frame RMS."""
    if smooth_frames <= 1 or len(rms) < 3:
        return rms.copy()
    half = smooth_frames // 2
    if smooth_frames == 3:
        kernel = np.array([0.25, 0.50, 0.25], dtype=np.float32)
    else:
        ramp = np.arange(1, half + 2, dtype=np.float32)
        kernel = np.concatenate([ramp, ramp[-2::-1]])
        kernel /= kernel.sum()
    padded = np.pad(rms, (len(kernel) // 2, len(kernel) // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(rms)].astype(np.float32)


def _fill_short_gaps(mask: np.ndarray, min_gap_frames: int) -> np.ndarray:
    """Fill False runs strictly between True runs that are shorter than min_gap_frames."""
    out = mask.copy()
    n = len(out)
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if i > 0 and j < n and (j - i) < min_gap_frames:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _remove_short_blips(mask: np.ndarray, min_speech_frames: int) -> np.ndarray:
    """Suppress isolated True runs shorter than min_speech_frames."""
    out = mask.copy()
    n = len(out)
    i = 0
    while i < n:
        if out[i]:
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_speech_frames:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def analyze_speech_activity(
    samples: np.ndarray,
    sample_rate: int,
    fps: int = DEFAULT_FPS,
    rms_threshold: float = DEFAULT_RMS_THRESHOLD,
    adaptive_floor_mult: float = 2.8,
    min_pause_sec: float = DEFAULT_MIN_PAUSE_SEC,
    min_speech_sec: float = DEFAULT_MIN_SPEECH_SEC,
    smooth_frames: int = 3,
    pad_start_sec: float = 0.0,
    pad_end_sec: float = 0.0,
    source_path: str = "<memory>",
    channels: int = 1,
) -> SpeechAnalysis:
    """
    Compute 24 fps per-frame speech-activity mask and smoothed RMS energy envelope.

    Distinguishes active speaking frames from thinking pauses (>= min_pause_sec,
    default 0.35s) while preventing rapid mouth chatter on micro-breaths or clicks.
    """
    if pad_start_sec > 0.0 or pad_end_sec > 0.0:
        z_start = np.zeros(int(round(pad_start_sec * sample_rate)), dtype=np.float32)
        z_end = np.zeros(int(round(pad_end_sec * sample_rate)), dtype=np.float32)
        sig = np.concatenate([z_start, samples.astype(np.float32), z_end])
    else:
        sig = samples.astype(np.float32)

    duration_sec = len(sig) / float(sample_rate) if sample_rate > 0 else 0.0
    n_frames = max(1, int(round(duration_sec * fps)))
    frame_len = sample_rate / float(fps)

    rms = np.zeros(n_frames, dtype=np.float32)
    for idx in range(n_frames):
        s0 = int(round(idx * frame_len))
        s1 = min(len(sig), int(round((idx + 1) * frame_len)))
        if s1 > s0:
            seg = sig[s0:s1]
            rms[idx] = float(np.sqrt(np.mean(seg * seg)))

    rms_smooth = _smooth_rms(rms, smooth_frames=smooth_frames)

    # Adaptive floor safeguard for tracks with gentle room tone (clamped to keep sensitivity high)
    noise_floor = float(np.percentile(rms_smooth, 10)) if len(rms_smooth) > 0 else 0.0
    eff_threshold = max(rms_threshold, min(0.032, noise_floor * adaptive_floor_mult))

    min_pause_frames = max(1, int(math.ceil(min_pause_sec * fps)))
    min_speech_frames = max(1, int(round(min_speech_sec * fps)))

    mask = rms_smooth > eff_threshold
    mask = _fill_short_gaps(mask, min_pause_frames)
    mask = _remove_short_blips(mask, min_speech_frames)
    mask = _fill_short_gaps(mask, min_pause_frames)

    # Extract contiguous speech bursts and internal thinking pauses
    speech_intervals: List[Tuple[float, float]] = []
    i = 0
    while i < n_frames:
        if mask[i]:
            j = i
            while j < n_frames and mask[j]:
                j += 1
            speech_intervals.append((i / float(fps), j / float(fps)))
            i = j
        else:
            i += 1

    pause_intervals: List[Tuple[float, float]] = []
    for k in range(len(speech_intervals) - 1):
        p_start = speech_intervals[k][1]
        p_end = speech_intervals[k + 1][0]
        if p_end - p_start >= min_pause_sec - (1.0 / fps):
            pause_intervals.append((p_start, p_end))

    if speech_intervals:
        leading_silence_sec = speech_intervals[0][0]
        trailing_silence_sec = max(0.0, duration_sec - speech_intervals[-1][1])
    else:
        leading_silence_sec = duration_sec
        trailing_silence_sec = 0.0

    active_speech_sec = sum(e - s for s, e in speech_intervals)
    internal_pause_sec = sum(e - s for s, e in pause_intervals)
    speech_ratio = float(np.mean(mask)) if n_frames > 0 else 0.0

    peak = float(np.max(np.abs(sig))) if len(sig) > 0 else 0.0
    overall_rms = float(np.sqrt(np.mean(sig * sig))) if len(sig) > 0 else 0.0
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-9))
    rms_dbfs = 20.0 * math.log10(max(overall_rms, 1e-9))

    return SpeechAnalysis(
        source_path=source_path,
        fps=fps,
        sample_rate=sample_rate,
        channels=channels,
        duration_sec=duration_sec,
        n_frames=n_frames,
        rms_threshold_used=eff_threshold,
        min_pause_sec=min_pause_sec,
        min_speech_sec=min_speech_sec,
        rms=rms,
        rms_smooth=rms_smooth,
        speech_mask=mask,
        speech_intervals=speech_intervals,
        pause_intervals=pause_intervals,
        leading_silence_sec=leading_silence_sec,
        trailing_silence_sec=trailing_silence_sec,
        active_speech_sec=active_speech_sec,
        internal_pause_sec=internal_pause_sec,
        speech_ratio=speech_ratio,
        peak_dbfs=peak_dbfs,
        rms_dbfs=rms_dbfs,
    )


def analyze_wav_file(
    wav_path: str,
    fps: int = DEFAULT_FPS,
    rms_threshold: float = DEFAULT_RMS_THRESHOLD,
    min_pause_sec: float = DEFAULT_MIN_PAUSE_SEC,
    min_speech_sec: float = DEFAULT_MIN_SPEECH_SEC,
    smooth_frames: int = 3,
    pad_start_sec: float = 0.0,
    pad_end_sec: float = 0.0,
) -> SpeechAnalysis:
    """Load a WAV file and return its full 24 fps SpeechAnalysis."""
    samples, sr, channels, _ = load_wav_mono(wav_path)
    return analyze_speech_activity(
        samples=samples,
        sample_rate=sr,
        fps=fps,
        rms_threshold=rms_threshold,
        min_pause_sec=min_pause_sec,
        min_speech_sec=min_speech_sec,
        smooth_frames=smooth_frames,
        pad_start_sec=pad_start_sec,
        pad_end_sec=pad_end_sec,
        source_path=wav_path,
        channels=channels,
    )


# ---------------------------------------------------------------------------
# Speech-Burst-Aligned Subtitle Segmentation Helpers
# ---------------------------------------------------------------------------
def chunk_text_for_captions(
    text: str,
    max_words: int = 12,
    min_words: int = 5,
    max_chars: int = 76,
) -> List[str]:
    """
    Split spoken text into readable caption chunks preferring sentence and
    clause boundaries without creating tiny 1-2 word orphan fragments.
    """
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean:
        return []
    words = clean.split(" ")
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0

    for idx, w in enumerate(words):
        cand_len = cur_len + (1 if cur else 0) + len(w)
        cur.append(w)
        cur_len = cand_len

        ends_sentence = bool(re.search(r'[.?!]["\']?$', w))
        ends_clause = bool(re.search(r'[,;:—]["\']?$', w))
        remaining = len(words) - (idx + 1)

        should_split = False
        if ends_sentence and len(cur) >= 3:
            should_split = True
        elif ends_clause and (len(cur) >= min_words or cur_len >= int(max_chars * 0.65)):
            should_split = True
        elif len(cur) >= max_words or cur_len >= max_chars:
            should_split = True

        # Avoid leaving a 1-2 word orphan at the very end
        if should_split and 0 < remaining <= 2 and cur_len + 15 <= max_chars + 18:
            should_split = False

        if should_split:
            chunks.append(" ".join(cur))
            cur = []
            cur_len = 0

    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _active_time_to_wall_clock(
    active_t: float,
    bursts: Sequence[Tuple[float, float]],
) -> Tuple[float, int]:
    """Map cumulative active-speech time (seconds) to wall-clock time + burst index."""
    acc = 0.0
    for idx, (s, e) in enumerate(bursts):
        d = max(0.0, e - s)
        if active_t <= acc + d + 1e-6 or idx == len(bursts) - 1:
            local = max(0.0, min(d, active_t - acc))
            return s + local, idx
        acc += d
    return bursts[-1][1], len(bursts) - 1


def align_subtitles_to_speech(
    text: str,
    analysis: SpeechAnalysis,
    time_offset: float = 0.0,
    max_words: int = 12,
    min_words: int = 5,
    max_chars: int = 76,
    snap_margin_sec: float = 0.18,
) -> List[SubtitleCue]:
    """
    Align subtitle chunks to actual speech bursts in `analysis.speech_intervals`
    rather than naively splitting uniformly across thinking pauses.

    If a chunk spans across a thinking pause (> min_pause_sec), its start/end
    times are snapped cleanly to burst edges when close, keeping captions
    tightly locked to spoken delivery.
    """
    chunks = chunk_text_for_captions(
        text, max_words=max_words, min_words=min_words, max_chars=max_chars
    )
    if not chunks:
        return []

    bursts = analysis.speech_intervals
    if not bursts:
        bursts = [(0.0, analysis.duration_sec)]

    total_active = sum(max(0.0, e - s) for s, e in bursts)
    if total_active <= 1e-6:
        total_active = analysis.duration_sec
        bursts = [(0.0, analysis.duration_sec)]

    # Weight each chunk by spoken character length (alphanumeric + small punctuation pause weight)
    def _spoken_weight(chunk: str) -> float:
        alnum = sum(1 for ch in chunk if ch.isalnum())
        punct = sum(1 for ch in chunk if ch in ",;:—") * 2.5 + sum(1 for ch in chunk if ch in ".?!") * 4.0
        return max(4.0, float(alnum) + punct)

    weights = [_spoken_weight(c) for c in chunks]
    total_w = sum(weights) or 1.0

    cues: List[SubtitleCue] = []
    acc_w = 0.0
    for chunk, w in zip(chunks, weights):
        u0 = total_active * (acc_w / total_w)
        u1 = total_active * ((acc_w + w) / total_w)
        acc_w += w

        t0, b0 = _active_time_to_wall_clock(u0, bursts)
        t1, b1 = _active_time_to_wall_clock(u1, bursts)

        # Snap onset forward to next burst if it landed right at the trailing edge of a burst
        if b0 < len(bursts) - 1 and (bursts[b0][1] - t0) < snap_margin_sec:
            b0 += 1
            t0 = bursts[b0][0]
        # Snap offset back to current burst end if it barely entered the next burst
        if b1 > b0 and (t1 - bursts[b1][0]) < snap_margin_sec:
            b1 -= 1
            t1 = bursts[b1][1]

        t0 = max(0.0, t0)
        t1 = max(t0 + 0.25, t1)
        if cues:
            prev_end_local = cues[-1].end - time_offset
            if t0 < prev_end_local:
                t0 = prev_end_local
                t1 = max(t0 + 0.20, t1)

        cues.append(
            SubtitleCue(
                start=t0 + time_offset,
                end=min(analysis.duration_sec, t1) + time_offset,
                text=chunk,
                burst_idx=b0,
            )
        )

    return cues


def naive_uniform_subtitles(
    text: str,
    duration_sec: float,
    pad_start: float = 0.22,
    pad_end: float = 0.35,
    max_words: int = 12,
    min_words: int = 5,
    max_chars: int = 76,
) -> List[SubtitleCue]:
    """Legacy uniform character-proportional subtitle timing (for drift comparison)."""
    chunks = chunk_text_for_captions(
        text, max_words=max_words, min_words=min_words, max_chars=max_chars
    )
    if not chunks:
        return []
    tot = sum(len(c) for c in chunks) or 1
    usable = max(0.5, duration_sec - pad_start - pad_end)
    out: List[SubtitleCue] = []
    cur_t = pad_start
    for c in chunks:
        dt = usable * (len(c) / tot)
        out.append(SubtitleCue(start=cur_t, end=cur_t + dt, text=c, burst_idx=-1))
        cur_t += dt
    return out


def compute_subtitle_sync_metrics(
    cues: Sequence[SubtitleCue],
    analysis: SpeechAnalysis,
    time_offset: float = 0.0,
) -> Dict[str, Any]:
    """
    Quantify caption-to-speech alignment accuracy against the 24 fps speech mask.
    """
    if not cues or analysis.n_frames == 0:
        return {
            "cue_count": 0,
            "first_onset_error_ms": 0.0,
            "last_offset_error_ms": 0.0,
            "caption_silence_bleed_pct": 0.0,
            "speech_covered_by_caption_pct": 0.0,
        }

    fps = analysis.fps
    n = analysis.n_frames
    cap_mask = np.zeros(n, dtype=bool)
    for c in cues:
        f0 = max(0, int(round((c.start - time_offset) * fps)))
        f1 = min(n, int(round((c.end - time_offset) * fps)))
        if f1 > f0:
            cap_mask[f0:f1] = True

    spk = analysis.speech_mask
    cap_frames = int(np.sum(cap_mask))
    spk_frames = int(np.sum(spk))
    silence_bleed = int(np.sum(cap_mask & (~spk)))
    spk_covered = int(np.sum(cap_mask & spk))

    first_spk = analysis.speech_intervals[0][0] if analysis.speech_intervals else 0.0
    last_spk = analysis.speech_intervals[-1][1] if analysis.speech_intervals else analysis.duration_sec

    first_err_ms = abs((cues[0].start - time_offset) - first_spk) * 1000.0
    last_err_ms = abs((cues[-1].end - time_offset) - last_spk) * 1000.0

    return {
        "cue_count": len(cues),
        "first_onset_error_ms": round(first_err_ms, 1),
        "last_offset_error_ms": round(last_err_ms, 1),
        "caption_silence_bleed_pct": round(100.0 * silence_bleed / max(1, cap_frames), 2),
        "speech_covered_by_caption_pct": round(100.0 * spk_covered / max(1, spk_frames), 2),
    }


# ---------------------------------------------------------------------------
# Full Q1-Q15 Manifest Builder & Verification
# ---------------------------------------------------------------------------
def build_verified_manifest(
    output_json_path: Optional[str] = DEFAULT_MANIFEST_PATH,
    fps: int = DEFAULT_FPS,
    min_pause_sec: float = DEFAULT_MIN_PAUSE_SEC,
    include_act1: bool = True,
) -> Dict[str, Any]:
    """
    Verify and analyze all 15 questions (Acts 1-4 = 60 clips), returning a
    structured manifest with durations, speech ratios, pause intervals, and
    burst-aligned subtitle timing metrics.
    """
    missing_files: List[str] = []
    invalid_durations: List[str] = []
    questions_out: List[Dict[str, Any]] = []

    if include_act1 and not os.path.isfile(BASELINE_MP4):
        missing_files.append(BASELINE_MP4)

    total_clips = 0
    total_duration_sec = 0.0

    for item in QUESTIONS_CATALOG:
        q = item["q"]
        q_entry: Dict[str, Any] = {
            "q": q,
            "title": item["title"],
            "acts": {},
        }

        # Act 1: extracted from BASELINE_MP4
        if include_act1 and os.path.isfile(BASELINE_MP4):
            a1_s, a1_e = item["act1_range"]
            samples, sr, ch, dur = extract_mp4_audio_segment(BASELINE_MP4, a1_s, a1_e, target_sr=24000)
            a1_analysis = analyze_speech_activity(
                samples=samples,
                sample_rate=sr,
                fps=fps,
                min_pause_sec=min_pause_sec,
                source_path=f"{BASELINE_MP4}#{a1_s:.2f}-{a1_e:.2f}",
                channels=ch,
            )
            a1_cues = align_subtitles_to_speech(item["act1_text"], a1_analysis)
            a1_metrics = compute_subtitle_sync_metrics(a1_cues, a1_analysis)
            if dur <= 0.3:
                invalid_durations.append(f"Q{q:02d}_act1 ({dur:.3f}s)")
            total_clips += 1
            total_duration_sec += a1_analysis.duration_sec
            q_entry["acts"]["act1"] = {
                **a1_analysis.to_summary_dict(),
                "time_range_in_baseline_mp4": [a1_s, a1_e],
                "text": item["act1_text"],
                "aligned_cues": [c.to_dict() for c in a1_cues],
                "sync_metrics": a1_metrics,
            }

        # Acts 2, 3, 4: standalone WAV files
        for act_num in (2, 3, 4):
            wav_key = f"act{act_num}_wav"
            txt_key = f"act{act_num}_text"
            wav_path = item[wav_key]
            text = item[txt_key]

            if not os.path.isfile(wav_path):
                missing_files.append(wav_path)
                continue

            analysis = analyze_wav_file(
                wav_path=wav_path,
                fps=fps,
                min_pause_sec=min_pause_sec,
            )
            if analysis.duration_sec <= 0.5:
                invalid_durations.append(f"Q{q:02d}_act{act_num} ({analysis.duration_sec:.3f}s)")

            aligned = align_subtitles_to_speech(text, analysis)
            naive = naive_uniform_subtitles(text, analysis.duration_sec, pad_start=0.0, pad_end=0.0)
            aligned_metrics = compute_subtitle_sync_metrics(aligned, analysis)
            naive_metrics = compute_subtitle_sync_metrics(naive, analysis)

            total_clips += 1
            total_duration_sec += analysis.duration_sec
            q_entry["acts"][f"act{act_num}"] = {
                **analysis.to_summary_dict(),
                "text": text,
                "aligned_cues": [c.to_dict() for c in aligned],
                "sync_metrics_aligned": aligned_metrics,
                "sync_metrics_naive": naive_metrics,
            }

        questions_out.append(q_entry)

    manifest = {
        "schema_version": "v3.0-agent04-dialogue-sync",
        "fps": fps,
        "min_pause_sec": min_pause_sec,
        "rms_threshold_base": DEFAULT_RMS_THRESHOLD,
        "baseline_intro": BASELINE_INTRO,
        "summary": {
            "total_questions": len(questions_out),
            "total_clips_verified": total_clips,
            "missing_files_count": len(missing_files),
            "missing_files": missing_files,
            "invalid_durations_count": len(invalid_durations),
            "invalid_durations": invalid_durations,
            "total_raw_audio_sec": round(total_duration_sec, 3),
        },
        "questions": questions_out,
    }

    if output_json_path:
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    return manifest


def run_self_test() -> Dict[str, Any]:
    """Run end-to-end verification across all Q1-Q15 WAVs and Act 1 clips."""
    manifest = build_verified_manifest(output_json_path=DEFAULT_MANIFEST_PATH, include_act1=True)
    s = manifest["summary"]

    assert s["total_questions"] == 15, f"Expected 15 questions, got {s['total_questions']}"
    assert s["missing_files_count"] == 0, f"Missing files detected: {s['missing_files']}"
    assert s["invalid_durations_count"] == 0, f"Invalid durations: {s['invalid_durations']}"
    assert s["total_clips_verified"] == 60, f"Expected 60 clips (15x4), got {s['total_clips_verified']}"

    # Verify per-frame mask integrity on Q1 Act 3 (known thinking-pause showcase)
    q1_a3 = analyze_wav_file(QUESTIONS_CATALOG[0]["act3_wav"])
    assert len(q1_a3.speech_mask) == q1_a3.n_frames
    assert len(q1_a3.rms_smooth) == q1_a3.n_frames
    assert q1_a3.speech_mask.dtype == np.bool_
    assert len(q1_a3.pause_intervals) >= 3, (
        f"Expected >=3 thinking pauses in Q1 Act 3, found {len(q1_a3.pause_intervals)}"
    )

    # Aggregate sync improvement across all 45 standalone WAVs
    aligned_onset_errs = []
    naive_onset_errs = []
    aligned_bleed = []
    naive_bleed = []
    act3_pauses_total = 0

    for q in manifest["questions"]:
        for act_k in ("act2", "act3", "act4"):
            a = q["acts"][act_k]
            aligned_onset_errs.append(a["sync_metrics_aligned"]["first_onset_error_ms"])
            naive_onset_errs.append(a["sync_metrics_naive"]["first_onset_error_ms"])
            aligned_bleed.append(a["sync_metrics_aligned"]["caption_silence_bleed_pct"])
            naive_bleed.append(a["sync_metrics_naive"]["caption_silence_bleed_pct"])
            if act_k == "act3":
                act3_pauses_total += a["pause_count"]

    print("=== AGENT 04 dialogue_sync.py SELF-TEST PASSED ===")
    print(f"Questions verified      : {s['total_questions']} / 15")
    print(f"Audio clips verified    : {s['total_clips_verified']} (45 WAVs + 15 Act 1 MP4 slices)")
    print(f"Missing files           : {s['missing_files_count']}")
    print(f"Invalid durations       : {s['invalid_durations_count']}")
    print(f"Total raw audio         : {s['total_raw_audio_sec']:.2f}s ({s['total_raw_audio_sec']/60:.2f} min)")
    print(f"Act 3 thinking pauses   : {act3_pauses_total} detected (> {DEFAULT_MIN_PAUSE_SEC:.2f}s)")
    print(
        f"Subtitle onset err (ms) : aligned mean={np.mean(aligned_onset_errs):.1f}ms "
        f"(max={np.max(aligned_onset_errs):.1f}ms) vs naive mean={np.mean(naive_onset_errs):.1f}ms"
    )
    print(
        f"Caption silence bleed   : aligned mean={np.mean(aligned_bleed):.2f}% "
        f"vs naive mean={np.mean(naive_bleed):.2f}%"
    )
    print(f"Manifest exported       : {DEFAULT_MANIFEST_PATH}")
    return manifest


if __name__ == "__main__":
    run_self_test()
