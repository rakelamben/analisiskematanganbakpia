"""Komponen UI reusable yang bersih, bebas icon/emoji, dan konsisten untuk 4-State App."""

from __future__ import annotations

import html
import streamlit as st

WIZARD_STEPS = [
    (1, "01", "Pengaturan"),
    (2, "02", "Input Citra"),
    (3, "03", "Proses Pipeline"),
    (4, "04", "Hasil Analisis"),
]


def inject_global_styles() -> None:
    """Menyuntikkan CSS design system editorial terang yang konsisten dan aksesibel."""
    st.markdown(
        """
        <style>
        html {
            scroll-behavior: smooth;
        }
        .stApp {
            background-color: #FAFAFA;
            color: #18181B;
        }
        .block-container {
            max-width: 1080px;
            margin: 0 auto;
            padding-top: 2.5rem;
            padding-bottom: 3rem;
        }
        /* Pastikan seluruh teks label & metrik berkontras tinggi pada tema terang */
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        .stRadio label,
        .stSelectbox label,
        .stSlider label {
            color: #18181B !important;
        }
        /* Hilangkan pil code hitam pekat */
        code {
            background-color: #F4F4F5 !important;
            color: #27272A !important;
            padding: 0.1rem 0.35rem !important;
            border-radius: 4px !important;
            font-size: 0.88em !important;
            border: 1px solid #E4E4E7;
        }
        /* Tabular numerals untuk angka sejajar */
        [data-testid="stMetricValue"],
        [data-testid="stDataFrame"],
        .tabular-num,
        .wizard-step,
        .step-card,
        .insight-value {
            font-variant-numeric: tabular-nums;
        }
        /* Fitts's Law & Tombol Terang Konsisten */
        div.stButton > button,
        div.stDownloadButton > button,
        [data-testid="stFileUploader"] button {
            min-height: 44px;
            padding: 0.55rem 1.15rem;
            border-radius: 8px;
            font-weight: 600;
            transition:
                background-color 160ms cubic-bezier(0.16, 1, 0.3, 1),
                border-color 160ms cubic-bezier(0.16, 1, 0.3, 1),
                transform 110ms cubic-bezier(0.7, 0, 0.84, 0),
                box-shadow 160ms cubic-bezier(0.16, 1, 0.3, 1);
        }
        div.stButton > button[kind="primary"] {
            background-color: #7C3F18;
            border: 1px solid #7C3F18;
            color: #FFFFFF;
        }
        div.stButton > button[kind="primary"]:hover:not(:disabled) {
            background-color: #643111;
            border-color: #643111;
            box-shadow: 0 4px 12px rgba(124, 63, 24, 0.18);
        }
        div.stButton > button[kind="primary"]:disabled {
            background-color: #D6C3B4;
            border-color: #D6C3B4;
            color: #FFFFFF;
            opacity: 1;
        }
        div.stButton > button[kind="secondary"],
        div.stDownloadButton > button,
        [data-testid="stFileUploader"] button {
            background-color: #FFFFFF;
            border: 1px solid #D4D4D8;
            color: #18181B;
        }
        div.stButton > button[kind="secondary"]:hover:not(:disabled),
        div.stDownloadButton > button:hover:not(:disabled),
        [data-testid="stFileUploader"] button:hover:not(:disabled) {
            background-color: #F4F4F5;
            border-color: #A1A1AA;
            color: #18181B;
        }
        div.stButton > button:active:not(:disabled),
        div.stDownloadButton > button:active:not(:disabled) {
            transform: translateY(1px);
        }
        /* Hanya 2 gaya kartu utama: card-surface & callout-insight */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 10px;
        }
        .card-surface {
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 10px;
            padding: 1rem 1.15rem;
        }
        .callout-insight {
            background-color: #FDF8F3;
            border: 1px solid #E6CFA7;
            border-left: 3px solid #7C3F18;
            border-radius: 8px;
            padding: 0.85rem 1.05rem;
            margin: 0.4rem 0 1rem 0;
            color: #18181B;
            font-size: 0.93rem;
            line-height: 1.55;
        }
        .callout-read {
            margin-top: 0.35rem;
            font-size: 0.87rem;
            color: #52525B;
        }
        /* Header & 4-Step Wizard Bar (Tanpa Eyebrow) */
        .app-header {
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-top: 4px solid #7C3F18;
            border-radius: 10px;
            padding: 1.15rem 1.35rem 1rem 1.35rem;
            margin-bottom: 1rem;
        }
        .app-title {
            font-size: 1.42rem;
            font-weight: 700;
            line-height: 1.28;
            color: #18181B;
            margin-bottom: 0.25rem;
        }
        .app-sub {
            font-size: 0.89rem;
            color: #52525B;
            margin-bottom: 0.85rem;
        }
        .wizard-bar {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 8px;
            padding-top: 0.75rem;
            border-top: 1px solid #E4E4E7;
        }
        .wizard-step {
            border: 1px solid #E4E4E7;
            background-color: #FAFAFA;
            border-radius: 7px;
            padding: 0.45rem 0.7rem;
            font-size: 0.82rem;
            color: #52525B;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .wizard-step-active {
            border-color: #7C3F18;
            background-color: #FDF8F3;
            color: #7C3F18;
            font-weight: 700;
        }
        .wizard-step-done {
            border-color: #BBF7D0;
            background-color: #F0FDF4;
            color: #166534;
            font-weight: 600;
        }
        .wizard-badge {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        @media (max-width: 760px) {
            .wizard-bar {
                grid-template-columns: repeat(2, 1fr);
            }
        }
        /* Grid 3 Kartu Jawaban Utama */
        .insight-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 14px;
            align-items: stretch;
            margin: 0.5rem 0 1rem 0;
        }
        .insight-card {
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-top: 3px solid #7C3F18;
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
        }
        .insight-label {
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #7C3F18;
            margin-bottom: 0.3rem;
        }
        .insight-value {
            font-size: 1.1rem;
            font-weight: 700;
            color: #18181B;
            margin-bottom: 0.4rem;
            white-space: nowrap;
        }
        .insight-desc {
            font-size: 0.88rem;
            color: #3F3F46;
            line-height: 1.5;
        }
        @media (max-width: 760px) {
            .insight-grid {
                grid-template-columns: 1fr;
            }
        }
        /* Strip Konfigurasi Ringkas & Alur Setup */
        .config-strip {
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 8px;
            padding: 0.65rem 1rem;
            font-size: 0.87rem;
            color: #3F3F46;
            margin-bottom: 0.9rem;
        }
        /* State 2: Tinggi header & thumbnail seragam */
        .cat-desc-box {
            min-height: 44px;
            font-size: 0.85rem;
            color: #52525B;
            line-height: 1.4;
            margin-bottom: 0.4rem;
        }
        .status-pill {
            display: block;
            border-radius: 7px;
            padding: 0.45rem 0.7rem;
            font-size: 0.84rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
            border: 1px solid #E4E4E7;
            min-height: 36px;
        }
        .status-pill-empty {
            background-color: #FAFAFA;
            color: #52525B;
        }
        .status-pill-ready {
            background-color: #F0FDF4;
            color: #166534;
            border-color: #BBF7D0;
        }
        .thumb-scroll-box {
            min-height: 155px;
            max-height: 250px;
            overflow-y: auto;
            border: 1px solid #E4E4E7;
            border-radius: 8px;
            background-color: #FAFAFA;
            padding: 8px;
            margin-top: 0.35rem;
            margin-bottom: 0.25rem;
        }
        .thumb-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 8px;
        }
        .thumb-item {
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 6px;
            overflow: hidden;
        }
        .thumb-item img {
            width: 100%;
            aspect-ratio: 1 / 1;
            object-fit: cover;
            display: block;
        }
        .thumb-cap {
            font-size: 0.74rem;
            color: #27272A;
            padding: 4px 6px 2px 6px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            font-variant-numeric: tabular-nums;
        }
        .thumb-meta {
            font-size: 0.71rem;
            color: #52525B;
            padding: 0 6px 5px 6px;
            font-variant-numeric: tabular-nums;
        }
        .thumb-empty {
            min-height: 135px;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: #71717A;
            font-size: 0.84rem;
            padding: 0.75rem;
        }
        /* State 3: Stepper & Skeleton Preview */
        .stepper-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin-bottom: 1rem;
        }
        .step-card {
            border-radius: 8px;
            padding: 0.7rem 0.75rem;
            border: 1px solid #E4E4E7;
            min-height: 76px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            font-size: 0.83rem;
        }
        .step-wait { background-color: #FFFFFF; color: #52525B; }
        .step-run  { background-color: #FDF8F3; color: #7C3F18; border-color: #7C3F18; font-weight: 700; }
        .step-done { background-color: #F0FDF4; color: #166534; border-color: #BBF7D0; font-weight: 600; }
        .preview-slot-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #18181B;
            margin: 0.75rem 0 0.5rem 0;
        }
        .skeleton-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            min-height: 230px;
        }
        .skeleton-card {
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 10px;
            padding: 10px;
        }
        .skeleton-box {
            width: 100%;
            aspect-ratio: 1 / 1;
            border-radius: 6px;
            background: linear-gradient(90deg, #F4F4F5 25%, #E4E4E7 50%, #F4F4F5 75%);
            background-size: 200% 100%;
            animation: shimmer-move 1.4s linear infinite;
        }
        .skeleton-label {
            height: 14px;
            width: 65%;
            margin-top: 8px;
            border-radius: 4px;
            background: #F4F4F5;
        }
        @keyframes shimmer-move {
            0% { background-position: 200% 0; }
            100% { background-position: -200% 0; }
        }
        /* State 4: Anchor Bar 1 baris 6 kolom (tanpa underline biru default) */
        .anchor-bar {
            display: grid;
            grid-template-columns: repeat(6, 1fr);
            gap: 8px;
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 10px;
            padding: 8px;
            margin: 0.65rem 0 1.2rem 0;
        }
        .anchor-bar a.anchor-link,
        .anchor-bar a.anchor-link:visited {
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            text-decoration: none !important;
            font-size: 0.8rem;
            font-weight: 600;
            color: #27272A !important;
            background-color: #FAFAFA;
            border: 1px solid #E4E4E7;
            border-radius: 6px;
            padding: 0.45rem 0.5rem;
            transition:
                background-color 150ms cubic-bezier(0.16, 1, 0.3, 1),
                border-color 150ms cubic-bezier(0.16, 1, 0.3, 1),
                color 150ms cubic-bezier(0.16, 1, 0.3, 1);
        }
        .anchor-bar a.anchor-link:hover {
            background-color: #FDF8F3;
            border-color: #7C3F18;
            color: #7C3F18 !important;
        }
        @media (max-width: 900px) {
            .anchor-bar {
                grid-template-columns: repeat(3, 1fr);
            }
        }
        .section-heading {
            font-size: 1.28rem;
            font-weight: 700;
            color: #18181B;
            margin: 0.25rem 0 0.35rem 0;
        }
        .footer-box {
            text-align: center;
            color: #52525B;
            font-size: 0.85rem;
            padding-top: 0.4rem;
        }
        @media (prefers-reduced-motion: reduce) {
            html { scroll-behavior: auto; }
            div.stButton > button,
            div.stDownloadButton > button,
            .anchor-bar a.anchor-link {
                transition: none !important;
            }
            div.stButton > button:active:not(:disabled),
            div.stDownloadButton > button:active:not(:disabled) {
                transform: none !important;
            }
            .skeleton-box {
                animation: none !important;
                background: #ECECEE !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(title: str, subtitle: str, active_step: int) -> None:
    """Merender header bersih tanpa eyebrow beserta 4-Step Wizard Bar."""
    steps_html: list[str] = []
    for step_num, code, label in WIZARD_STEPS:
        if step_num < active_step:
            cls = "wizard-step wizard-step-done"
            status_txt = "Selesai"
        elif step_num == active_step:
            cls = "wizard-step wizard-step-active"
            status_txt = "Aktif"
        else:
            cls = "wizard-step"
            status_txt = "Berikutnya"
        steps_html.append(
            f"<div class='{cls}'><span>{code} {html.escape(label)}</span>"
            f"<span class='wizard-badge'>{status_txt}</span></div>"
        )

    st.markdown(
        f"""
        <div class="app-header">
            <div class="app-title">{html.escape(title)}</div>
            <div class="app-sub">{html.escape(subtitle)}</div>
            <div class="wizard-bar">{''.join(steps_html)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(
    section_id: str,
    num: int,
    title: str,
    takeaway: str,
    how_to_read: str,
) -> None:
    """Pembuka standar tiap seksi hasil: judul, inti temuan langsung, dan cara membaca."""
    st.markdown(
        f"""
        <div id="{html.escape(section_id)}"></div>
        <div class="section-heading">{num}. {html.escape(title)}</div>
        <div class="callout-insight">
            <div><b>Inti Temuan:</b> {takeaway}</div>
            <div class="callout-read"><b>Cara Membaca:</b> {how_to_read}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_cards(cards: list[dict[str, str]]) -> None:
    """Merender 3 kartu jawaban utama dengan tinggi seragam."""
    items_html: list[str] = []
    for c in cards:
        items_html.append(
            f"<div class='insight-card'>"
            f"<div class='insight-label'>{html.escape(c['label'])}</div>"
            f"<div class='insight-value'>{html.escape(c['value'])}</div>"
            f"<div class='insight-desc'>{c['desc']}</div>"
            f"</div>"
        )
    st.markdown(f"<div class='insight-grid'>{''.join(items_html)}</div>", unsafe_allow_html=True)


def render_nav_actions(position_tag: str) -> None:
    """Baris navigasi seragam untuk kembali ke halaman awal atau mengubah input."""
    c1, c2, _ = st.columns([1.4, 1.3, 2.3], gap="small")
    with c1:
        if st.button("Kembali ke Halaman Awal", type="primary", width="stretch", key=f"btn_home_{position_tag}"):
            st.session_state["page_state"] = "setup"
            st.rerun()
    with c2:
        if st.button("Ubah Input Gambar", width="stretch", key=f"btn_back_input_{position_tag}"):
            st.session_state["page_state"] = "input"
            st.rerun()


def render_footer(team_members: list[dict[str, str]]) -> None:
    """Merender footer tim peneliti di bagian bawah halaman."""
    st.divider()
    members_str = " | ".join(f"{m['nama']} ({m['nim']})" for m in team_members)
    st.markdown(
        f"<div class='footer-box'>Tim Peneliti: {html.escape(members_str)} - Universitas Negeri Yogyakarta</div>",
        unsafe_allow_html=True,
    )


def scroll_to_top() -> None:
    """Mengembalikan posisi scroll ke paling atas saat berpindah ke halaman hasil."""
    try:
        st.iframe(
            """
            <html><body style='margin:0;padding:0;'>
            <script>
            try {
                const doc = window.parent.document;
                window.parent.scrollTo({top: 0, behavior: 'instant'});
                const mainView = doc.querySelector('[data-testid="stAppViewContainer"]') || doc.querySelector('section.main');
                if (mainView) mainView.scrollTo({top: 0, behavior: 'instant'});
            } catch (e) {}
            </script>
            </body></html>
            """,
            height=1,
        )
    except Exception:
        pass
