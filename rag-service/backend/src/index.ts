import "dotenv/config";
import { GoogleGenAI } from "@google/genai"

const apiKey = process.env.GEMINI_API_KEY;
if (!apiKey) {
    throw new Error("Missing GEMINI_API_KEY in .env");
}

const ai = new GoogleGenAI({ apiKey });

async function main(): Promise<void> {
    const response = await ai.models.generateContent({
        model: 'gemini-3.5-flash',
        contents: 'Replay with one short sentence confiming Typescript Gemini setup works'
    })

    console.log(response.text)
}

main().catch((err: unknown) => {
    console.error("Failed to call Gemini API:", err)
    process.exit(1)
})