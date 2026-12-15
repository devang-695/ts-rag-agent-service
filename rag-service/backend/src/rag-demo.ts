import "dotenv/config";
import { GoogleGenAI } from "@google/genai";

interface DocChunk {
    id: string,
    text: string,
    embedding: number[];
}

const apiKey = process.env.GEMINI_API_KEY;
if (!apiKey) {
    throw new Error("Missing GEMINI_API_KEY in .env")
}

const ai = new GoogleGenAI({ apiKey });
const EMBEDDING_MODEL = 'gemini-embedding-2';
const CHAT_MODEL = "gemini-3.5-flash";

const rawDocs: Array<{ id: string, text: string }> = [
    {
        id: 'doc-1',
        text: 'Redis Consumer Groups track unacknowledged message in the Pending Entries List (PEL). Use XACK after processing and XCLAIM to recover stalled message from dead consumers.'
    },
    {
        id: 'doc-2',
        text: 'In RAG pipelines, chunk size and overlap directly affect retrieval precision and token cost. Ground prompts should instruct the model to cite or abstain when context lacks the answer.'
    },
    {
        id: 'doc-3',
        text: 'Node.js executes Javascript on a Single main thread while offloading libuv I/O tasks across event loop phases: timers, pending callbacks, idle/prepare, poll, check, and close.'
    }
]

async function embedText(text: string): Promise<number[]> {
    const res = await ai.models.embedContent({
        model: EMBEDDING_MODEL,
        contents: text,
        config: { outputDimensionality: 768 }
    })

    const values = res.embeddings?.[0]?.values;
    if (!values || values.length === 0) {
        throw new Error("Empty embedding returned from GEMINI API.")
    }
    return values
}

function cosineSimilarity(a: number[], b: number[]): number {
    let dot = 0;
    let normA = 0;
    let normB = 0;

    for (let i = 0; i < a.length; i++) {
        const valA = a[i] ?? 0;
        const valB = b[i] ?? 0;
        dot += valA * valB
        normA += valA * valA
        normB += valB * valB
    }

    const denominator = Math.sqrt(normA) * Math.sqrt(normB)
    return denominator === 0 ? 0 : dot / denominator;
}


async function ingestDocuments(docs: Array<{ id: string, text: string }>): Promise<DocChunk[]> {
    const indexed: DocChunk[] = [];
    for (const doc of docs) {
        const embedding = await embedText(doc.text);
        indexed.push({ id: doc.id, text: doc.text, embedding })
    }
    return indexed
}

async function askWithRag(question: string, index: DocChunk[]): Promise<string> {
    const queryEmbedding = await embedText(question);
    const topChunks = index.map((chunk) => ({
        ...chunk,
        score: cosineSimilarity(queryEmbedding, chunk.embedding)
    }))
        .sort((a, b) => b.score - a.score)
        .slice(0, 2)

    const contextBlock = topChunks
        .map((c) => `[${c.id} | score=${c.score.toFixed(3)}] ${c.text}`)
        .join('\n')

    const response = await ai.models.generateContent({
        model: CHAT_MODEL,
        contents: [
            {
                role: "user",
                parts: [
                    {
                        text: `Answer strictly using the context below. If the answer is not in the context, say "Not found in context. "\n\nContext:\n${contextBlock}\n\nQuestion: ${question}`,
                    }
                ]
            }
        ]
    })
    return response.text ?? "No response text returned"
}

async function main(): Promise<void> {
    const index = await ingestDocuments(rawDocs);
    const answer = await askWithRag(
        "How do I Recover message if a consumer crashes before XACK",
        index
    )
    console.log("RAG Answer:\n", answer)
}

main().catch((err: unknown) => {
    console.error("RAG pipeline failed:", err)
    process.exit(1)
})