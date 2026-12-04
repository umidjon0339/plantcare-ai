// UI text in every supported language. Disease names and advice come from the API
// (`?lang=`), so only interface text lives here.

export const LANGUAGES = ["uz", "en"] as const;
export type Lang = (typeof LANGUAGES)[number];
export const DEFAULT_LANG: Lang = "uz";

export type UploadProblem = "type" | "empty" | "size";

const uz = {
  langName: "Oʻzbekcha",
  title: "Oʻsimligingiz sogʻlommi?",
  subtitle: "Barg rasmini yuklang — sunʼiy intellekt kasallikni aniqlashga yordam beradi.",
  steps: ["Rasm yuklang", "Tekshiring", "Natijani oling"],
  status: {
    checking: "Ulanmoqda…",
    ready: "Model tayyor",
    noModel: "Model yuklanmagan",
    offline: "Server bilan aloqa yoʻq",
  },
  upload: {
    drop: "Barg rasmini shu yerga tashlang",
    or: "yoki",
    choose: "Rasm tanlash",
    hint: (mb: number) => `JPG, PNG yoki WebP · ${mb} MB gacha`,
    tip: "Bitta bargni yaqindan, yorugʻda suratga oling",
    change: "Boshqa rasm",
    preview: (name: string) => `Tanlangan rasm: ${name}`,
    problems: {
      type: "Bu rasm formati qoʻllanmaydi. JPG, PNG yoki WebP yuklang.",
      empty: "Fayl boʻsh.",
      size: (mb: number) => `Fayl juda katta. Eng koʻpi ${mb} MB.`,
    },
  },
  analyze: "Tekshirish",
  analyzing: "Tekshirilmoqda…",
  waiting: "Natija shu yerda chiqadi",
  waitingHint: "Chapda rasm tanlang va «Tekshirish» tugmasini bosing.",
  result: {
    healthy: "Sogʻlom",
    disease: "Kasallik belgisi",
    confidence: "Ishonch",
    confidenceNote: "Model bahosi — kafolat emas",
    uncertain: "Natija noaniq. Bitta bargni yaqinroqdan, yaxshi yorugʻda qayta suratga oling.",
    advice: "Nima qilish kerak",
    others: "Boshqa ehtimollar",
    more: "Batafsil",
    less: "Yopish",
    symptoms: "Belgilari",
    sources: "Manbalar",
    again: "Yangi rasm",
  },
  errors: {
    title: "Tekshirib boʻlmadi",
    offline: "Serverga ulanib boʻlmadi. Backend ishga tushganini tekshiring.",
    noModel: "Serverda model yuklanmagan.",
    tooLarge: "Fayl juda katta.",
    badType: "Bu fayl turi qoʻllanmaydi.",
    badImage: "Fayl rasm emas yoki shikastlangan.",
    generic: "Nimadir xato ketdi. Qayta urinib koʻring.",
  },
  info: {
    open: "Qanday ishlaydi?",
    close: "Yopish",
    title: "Qanday ishlaydi?",
    how: [
      "Bitta barg rasmini yuklaysiz.",
      "Neyron tarmoq rasmni oʻrganilgan holatlar bilan solishtiradi.",
      "Eng ehtimolli holat, ishonch darajasi va maslahatlar koʻrsatiladi.",
    ],
    knows: "Nimalarni taniydi",
    conditions: (n: number) => `${n} ta holat`,
    limitsTitle: "Bilish kerak",
    limits: [
      "Laboratoriya rasmlarida oʻrgatilgan: daladagi rasmlarda xato koʻproq boʻladi.",
      "Faqat roʻyxatdagi holatlarni taniydi — boshqa rasmga ham shulardan birini aytadi.",
      "Bu agronom tashxisi emas. Muhim qarorlar uchun mutaxassisga murojaat qiling.",
    ],
  },
  disclaimer: "Faqat taʼlim maqsadida. Agronom tashxisi oʻrnini bosmaydi.",
};

type Dictionary = typeof uz;

const en: Dictionary = {
  langName: "English",
  title: "Is your plant healthy?",
  subtitle: "Upload a leaf photo and AI will help spot possible diseases.",
  steps: ["Upload a photo", "Check it", "Get the result"],
  status: {
    checking: "Connecting…",
    ready: "Model ready",
    noModel: "No model loaded",
    offline: "Server unreachable",
  },
  upload: {
    drop: "Drop a leaf photo here",
    or: "or",
    choose: "Choose a photo",
    hint: (mb: number) => `JPG, PNG or WebP · up to ${mb} MB`,
    tip: "One leaf, close up, in good light",
    change: "Another photo",
    preview: (name: string) => `Selected photo: ${name}`,
    problems: {
      type: "This image format is not supported. Use JPG, PNG or WebP.",
      empty: "The file is empty.",
      size: (mb: number) => `The file is too large. The limit is ${mb} MB.`,
    },
  },
  analyze: "Check leaf",
  analyzing: "Checking…",
  waiting: "Your result will appear here",
  waitingHint: "Choose a photo on the left and press “Check leaf”.",
  result: {
    healthy: "Healthy",
    disease: "Disease signs",
    confidence: "Confidence",
    confidenceNote: "Model score, not a guarantee",
    uncertain: "Uncertain result. Retake the photo of a single leaf, closer and in better light.",
    advice: "What to do",
    others: "Other possibilities",
    more: "Details",
    less: "Hide",
    symptoms: "Symptoms",
    sources: "Sources",
    again: "New photo",
  },
  errors: {
    title: "Could not check the photo",
    offline: "Cannot reach the server. Check that the backend is running.",
    noModel: "No model is loaded on the server.",
    tooLarge: "The file is too large.",
    badType: "This file type is not supported.",
    badImage: "The file is not an image or is damaged.",
    generic: "Something went wrong. Please try again.",
  },
  info: {
    open: "How it works",
    close: "Close",
    title: "How it works",
    how: [
      "You upload a photo of one leaf.",
      "A neural network compares it with the conditions it has learned.",
      "You see the most likely condition, a confidence score and advice.",
    ],
    knows: "What it recognises",
    conditions: (n: number) => `${n} conditions`,
    limitsTitle: "Good to know",
    limits: [
      "Trained on lab photos: expect more mistakes on field photos.",
      "It only knows the listed conditions and will pick one of them for any image.",
      "Not an agronomist's diagnosis. Ask an expert before important decisions.",
    ],
  },
  disclaimer: "Educational use only. Not a substitute for an agronomist.",
};

export const DICTIONARIES: Record<Lang, Dictionary> = { uz, en };
export type { Dictionary };
