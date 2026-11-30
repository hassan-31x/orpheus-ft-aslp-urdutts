"""Single source of truth for the recording script. build_kit.py turns this into script.csv, the guide and the recorder."""
CORE = ["neutral", "happy", "sad", "angry", "fearful", "surprised"]
OPTIONAL = ["excited", "serious"]
EMOTIONS = {
    # name: (Urdu label, colour, one-line how-to, imagine this)
    "neutral":   ("عام", "#6b7280", "Calm, plain, like reading the news. No feeling in the voice.", "You are telling a friend the time of a train."),
    "happy":     ("خوش", "#d97706", "Smile while you speak. Brighter, a little higher and quicker.", "You just got the news you were waiting for."),
    "sad":       ("اداس", "#2563eb", "Slower, softer, lower. Heavy and tired. Do not cry through the words.", "You are remembering someone you have lost."),
    "angry":     ("غصہ", "#dc2626", "Firm, sharp, forceful. Stress key words. Intense, but do not shout into the mic.", "Someone has broken your trust, again."),
    "fearful":   ("خوف", "#7c3aed", "Hushed and shaky, a bit breathy and fast. Hesitant. Still clearly audible.", "You hear footsteps behind you in the dark."),
    "surprised": ("حیرت", "#0891b2", "A sudden jump in pitch, wide-eyed, rising at the end. Short bursts.", "A person you thought was far away walks in."),
    "excited":   ("جوش", "#db2777", "Very energetic and fast, loud-ish, rising. Bigger than happy.", "Your team has just scored in the last minute."),
    "serious":   ("سنجیدہ", "#0f766e", "Steady, low, measured and formal. No smile, no hurry.", "You are announcing something important to a room."),
}

# Block A: neutral-content sentences. Every one is read in every emotion (parallel data: same words, different emotion).
A = [
    "آج شام کو میں تمہارے گھر آؤں گا۔",
    "تم نے یہ بات مجھے پہلے کیوں نہیں بتائی؟",
    "کھانا میز پر رکھا ہوا ہے۔",
    "کل رات بہت دیر تک بارش ہوتی رہی۔",
    "یہ خط میں نے آج صبح ڈاک میں ڈالا ہے۔",
    "وہ اپنے کمرے میں اکیلا بیٹھا ہوا تھا۔",
    "ہم سب کل صبح دس بجے یہاں جمع ہوں گے۔",
    "اس نے چابی میز پر رکھی اور باہر چلا گیا۔",
    "مجھے اس بارے میں کچھ نہیں معلوم۔",
    "آج کا اخبار ابھی تک نہیں آیا۔",
    "تمہاری گاڑی گلی کے کونے پر کھڑی ہے۔",
    "امی نے کہا ہے کہ ابھی گھر واپس آ جاؤ۔",
    "دکان بند ہونے سے پہلے دودھ لے آنا۔",
    "اس کا فون صبح سے مسلسل بج رہا ہے۔",
    "میں نے ساری رات یہی سوچا ہے۔",
    "بچے کھیلتے کھیلتے اچانک خاموش ہو گئے۔",
    "اب فیصلہ تمہیں خود کرنا ہوگا۔",
    "اس نے دروازے پر دستک دی اور انتظار کیا۔",
    "ہمارا نتیجہ آج دوپہر کو آنے والا ہے۔",
    "یہ بات ہم دونوں کے درمیان ہی رہنی چاہیے۔",
]
# Block T: held-out test sentences. Read in every emotion like block A, but NEVER trained on (they are the benchmark).
T = [
    "میں کل صبح دفتر جاؤں گا اور شام کو واپس آؤں گا۔",
    "دروازہ کھلا ہوا تھا اور کمرے میں کوئی نہیں تھا۔",
    "آج بازار میں کافی رش تھا اور دکانیں دیر تک کھلی رہیں۔",
    "فون کی گھنٹی بجی اور اس نے خاموشی سے اٹھا لیا۔",
    "وہ ہمیشہ کی طرح وقت پر اسٹیشن پہنچ گیا۔",
]
# Block B: the words match the emotion (6 per emotion).
B = {
    "neutral": [
        "آج موسم صاف ہے اور ہوا میں ہلکی ٹھنڈک ہے۔",
        "دفتر کا وقت صبح نو بجے سے شام پانچ بجے تک ہے۔",
        "یہ راستہ سیدھا بازار کی طرف جاتا ہے۔",
        "میں نے کل رات کھانے میں دال اور چاول کھائے۔",
        "ٹرین دوپہر دو بجے لاہور پہنچے گی۔",
        "کتاب کی قیمت چار سو روپے ہے۔",
    ],
    "happy": [
        "مبارک ہو! آج میرا رشتہ پکا ہو گیا ہے!",
        "واہ، کیا شاندار دعوت تھی، مزہ آ گیا!",
        "ہم جیت گئے، ہم جیت گئے!",
        "آخرکار مجھے وہ نوکری مل ہی گئی جس کا میں انتظار کر رہا تھا!",
        "آج تو عید جیسا مزہ آ رہا ہے!",
        "تمہیں دیکھ کر دل خوش ہو گیا، بہت دنوں بعد آئے ہو!",
    ],
    "sad": [
        "امی کے جانے کے بعد یہ گھر کبھی گھر نہیں لگا۔",
        "مجھے بہت افسوس ہے، اب کچھ بھی پہلے جیسا نہیں رہا۔",
        "کاش میں اس دن اس کے پاس رک جاتا۔",
        "اب تو کسی سے بات کرنے کو بھی دل نہیں چاہتا۔",
        "وہ چلا گیا اور میں خالی ہاتھ رہ گیا۔",
        "ہر طرف خاموشی ہے اور میرا دل بہت بھاری ہے۔",
    ],
    "angry": [
        "بس بہت ہو گیا، اب ایک لفظ بھی مت بولنا!",
        "تم نے میرے بھروسے کا یہ صلہ دیا ہے؟",
        "نکل جاؤ میرے گھر سے، ابھی اسی وقت!",
        "مجھے تم سے ایسی بدتمیزی کی امید نہیں تھی!",
        "کتنی بار کہا ہے کہ میری چیزوں کو ہاتھ مت لگایا کرو!",
        "تم ہمیشہ یہی کرتے ہو اور پھر معافی مانگ لیتے ہو!",
    ],
    "fearful": [
        "وہ دیکھو، کوئی ہمارے پیچھے آ رہا ہے!",
        "مجھے ڈر لگ رہا ہے، یہاں کوئی ہے!",
        "اگر انہیں پتا چل گیا تو ہم دونوں مارے جائیں گے!",
        "خدا کے لیے دروازہ بند کر دو، وہ آ گیا ہے!",
        "اندھیرے میں مجھے کسی کے قدموں کی آواز آ رہی ہے۔",
        "میرے ہاتھ کانپ رہے ہیں، پتا نہیں اب کیا ہوگا۔",
    ],
    "surprised": [
        "اچھا! تم یہاں کب آئے، مجھے تو خبر ہی نہیں تھی!",
        "ارے واہ، یہ سب تم نے خود بنایا ہے؟",
        "کیا؟ یہ کیسے ہو سکتا ہے؟",
        "میں تو یقین ہی نہیں کر سکتا، وہ واپس آ گیا!",
        "ارے، یہ تو بالکل غیر متوقع تھا!",
        "سچ میں؟ تم نے مجھے پہلے کیوں نہیں بتایا؟",
    ],
    "excited": [
        "یہ ہوا نہ کام، آج تو ہم نے کمال کر دیا!",
        "جلدی کرو، میچ شروع ہونے والا ہے!",
        "یقین کرو، ہم فائنل میں پہنچ گئے ہیں!",
        "چلو چلو، آج رات سب کچھ نیا ہونے والا ہے!",
    ],
    "serious": [
        "یہ فیصلہ بہت سوچ سمجھ کر کیا گیا ہے۔",
        "آج کی میٹنگ کا موضوع انتہائی اہم ہے، توجہ سے سنیں۔",
        "قانون سب کے لیے برابر ہے اور اس پر عمل لازمی ہے۔",
        "میں آپ کو آخری بار خبردار کر رہا ہوں۔",
    ],
}
# Block H: hard words (the words the model fails on in our mining run: Arabic/Persian-origin vocabulary, خ ق ض ع, everyday weak words). Neutral.
H = [
    "مجھے آپ کی خدمت میں حاضر ہو کر بڑی خوشی ہوئی۔",
    "اللہ کی رحمت سے کوئی مایوس نہیں ہوتا۔",
    "دادا جان ہمیں ہر رات ایک نئی حکایت سناتے تھے۔",
    "کھیت کی خاک میں ہمارے بزرگوں کی محنت شامل ہے۔",
    "اس کے قلب میں سب کے لئے نرمی اور محبت تھی۔",
    "بیماری کے بعد وہ بہت ضعیف اور کمزور ہو گیا ہے۔",
    "مجلس میں سب لوگ نہایت ادب سے بیٹھے ہوئے تھے۔",
    "لائبریری میں تاریخ اور ادب کی کئی قدیم کتب موجود ہیں۔",
    "اخوت اور بھائی چارے کے بغیر کوئی معاشرہ ترقی نہیں کرتا۔",
    "سب نے اس منصوبے کی موافقت کی اور کام شروع ہو گیا۔",
    "اس مسئلے کے کئی اسباب ہیں اور ہر سبب کی الگ تعریف ہے۔",
    "اس لفظ کے معنی سمجھنے کے لیے لغت دیکھنی پڑتی ہے۔",
    "وہ محض ایک معمولی بات تھی، مگر اس نے سب کچھ بدل دیا۔",
    "ملاقات کے دوران انہوں نے اپنی کیفیت بیان کی۔",
    "مجھے آپ سے اتنی عنایت کی توقع نہیں تھی۔",
    "بعض لوگ خواہش تو بہت کرتے ہیں مگر محنت نہیں کرتے۔",
    "سائنس دان نے پانی کے ہر قطرے کا باریک بینی سے مشاہدہ کیا۔",
    "ڈاکٹر نے کہا کہ زخم گہرا نہیں ہے اور کوئی خطرہ نہیں۔",
    "اگرچہ بازار میں رش تھا لیکن دکانیں کھلی رہیں۔",
    "مجھے اس کام پر پورا بھروسہ ہے، تمہیں کوئی تکلیف نہیں ہوگی۔",
]
# Block P: phonetic coverage (aspirates, retroflex, ق غ خ ص ض ظ, nasal ں, loanwords, numbers, questions). Neutral.
P = [
    "ٹھنڈی ہوا میں پھول کھلتے ہیں اور بچے بھاگتے ہیں۔",
    "گھر کے باہر بڑی گاڑی کھڑی ہے۔",
    "قاضی صاحب نے غریبوں کو صدقہ اور خیرات دی۔",
    "ضرورت کے وقت ظالم لوگ بھی خاموش ہو جاتے ہیں۔",
    "موبائل فون اور ٹیکسی کے بغیر آج کل گزارہ مشکل ہے۔",
    "ڈاکٹر نے مریض کو ہسپتال میں داخل کر لیا۔",
    "اس نے آنکھیں بند کیں اور گہری سانس لی۔",
    "وہاں دو سو پچاس روپے کے تین ٹکٹ لینے ہیں۔",
    "کیا تم نے وہ کتاب پڑھی ہے جو میں نے تمہیں دی تھی؟",
    "چائے ٹھنڈی ہو گئی، گرم کر دوں یا نئی بنا دوں؟",
]
# Block L: long sentences (the model pauses at random inside long sentences). Neutral ones; read commas as short natural pauses, nowhere else.
L_NEUTRAL = [
    "صبح سویرے جب سورج ابھی پوری طرح نہیں نکلا تھا، ہم سب گھر سے نکلے اور پہاڑوں کی طرف روانہ ہو گئے۔",
    "اگر تم وقت پر پہنچ جاتے تو شاید ہمیں یہ سب کچھ نہ دیکھنا پڑتا، لیکن اب پچھتانے سے کیا فائدہ۔",
    "بازار میں سبزی، پھل، کپڑے اور برتن، ہر چیز مل رہی تھی، مگر قیمتیں آسمان سے باتیں کر رہی تھیں۔",
    "استاد نے طلبہ کو سمجھایا کہ محنت، لگن اور صبر کے بغیر کوئی بھی منزل آسانی سے حاصل نہیں ہوتی۔",
    "رات کے آخری پہر میں جب سارا شہر سو رہا تھا، وہ اکیلا کھڑکی کے پاس بیٹھ کر پرانی یادوں میں کھویا رہا۔",
    "ہم نے طے کیا ہے کہ اگلے مہینے کی پہلی تاریخ کو سب مل کر گاؤں جائیں گے اور وہاں کچھ دن گزاریں گے۔",
    "اس نے کہا کہ وہ کل شام تک کام مکمل کر دے گا، لیکن مجھے یقین نہیں کہ وہ اپنا وعدہ نبھا سکے گا۔",
    "دریا کے کنارے ایک چھوٹا سا گاؤں تھا، جہاں لوگ صبح سے شام تک کھیتوں میں کام کرتے اور رات کو چوپال میں بیٹھتے۔",
    "جب میں نے پہلی بار اس شہر کو دیکھا تو مجھے لگا کہ یہاں ہر گلی کی اپنی ایک کہانی ہے۔",
    "بچوں نے جب نانی سے کہانی سنانے کی ضد کی تو انہوں نے مسکرا کر پرانی دعائیں پڑھیں اور کہانی شروع کی۔",
]
L_EMO = {
    "happy": "اتنے برسوں کی محنت کے بعد آج جب نتیجہ آیا تو سب کی آنکھوں میں خوشی کے آنسو تھے، اور گھر میں مٹھائی بٹ رہی تھی!",
    "angry": "میں نے تمہیں ہزار بار سمجھایا تھا کہ یہ راستہ ٹھیک نہیں، مگر تم نے میری ایک نہ سنی، اور اب سارا الزام مجھ پر ڈال رہے ہو!",
    "sad": "وہ پرانا گھر، وہ صحن، وہ نیم کا درخت، سب کچھ ویسا ہی ہے، بس وہ آواز اب کبھی سنائی نہیں دے گی۔",
    "fearful": "رات کو اچانک بجلی چلی گئی، اور پھر کسی نے دھیرے سے دروازہ کھولا، میرا دل زور زور سے دھڑکنے لگا۔",
}


def build_rows():
    """Ordered recording script. One round per emotion keeps the actor in one mood; then the neutral-only extras."""
    rows = []

    def add(block, emotion, text, split="train", optional=False, key=""):
        rows.append(dict(seq=len(rows) + 1, id=f"{block}{key}_{emotion}", block=block, emotion=emotion, text=text, split=split, optional=optional))

    for emo in CORE:
        for i, t in enumerate(A, 1):
            add("A", emo, t, key=f"{i:02d}")
        for i, t in enumerate(T, 1):
            add("T", emo, t, split="test", key=f"{i:02d}")
        for i, t in enumerate(B[emo], 1):
            add("B", emo, t, key=f"{i:02d}")
        if emo in L_EMO:
            add("L", emo, L_EMO[emo], key="E")
    for i, t in enumerate(H, 1):
        add("H", "neutral", t, key=f"{i:02d}")
    for i, t in enumerate(P, 1):
        add("P", "neutral", t, key=f"{i:02d}")
    for i, t in enumerate(L_NEUTRAL, 1):
        add("L", "neutral", t, key=f"{i:02d}")
    for emo in OPTIONAL:  # optional extras: two tags we have no data for
        for i, t in enumerate(A[:10], 1):
            add("A", emo, t, optional=True, key=f"{i:02d}")
        for i, t in enumerate(B[emo], 1):
            add("B", emo, t, optional=True, key=f"{i:02d}")
    return rows


BLOCKS = {
    "A": "Parallel: neutral words, read in every emotion",
    "T": "Test sentences (held out from training), read in every emotion",
    "B": "Emotion-matched: the words fit the emotion",
    "H": "Hard words (what the model mispronounces)",
    "P": "Sound coverage (aspirated, retroflex, ق غ خ ص ض ظ, loanwords, numbers, questions)",
    "L": "Long sentences (steady rhythm, pause only at commas)",
}
