# Verbatim AI Transcriber

موقع وتطبيق خلفي لتفريغ المحاضرات الصوتية والمرئية تفريغًا حرفيًا (**Verbatim Transcription**) مع دعم التبديل اللغوي بين العربية (المصرية والفصحى) والإنجليزية، والتوقيتات الزمنية القابلة للنقر، وإعادة تفريغ المقاطع، والتصدير.

## التشغيل السريع

1. تثبيت المكتبات:
   ```bash
   pip install -r requirements.txt
   ```
2. التأكد من تثبيت `ffmpeg` وإضافته إلى `PATH`.
3. ضبط مفتاح `GROQ_API_KEY` وتشغيل الخادم:
   ```bash
   # PowerShell
   $env:GROQ_API_KEY="your_groq_api_key_here"; py -m uvicorn server:app --reload
   ```
4. فتح المتصفح على `http://127.0.0.1:8000`.
