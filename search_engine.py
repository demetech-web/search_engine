import chromadb
import numpy as np
from gensim.models import Word2Vec

faqs = [
    {"id": "faq1", "category": "services", "text": "we build custom software multi tenant saas platforms and web portals"},
    {"id": "faq2", "category": "voip", "text": "our team deploys asterisk pjsip ari and ami telecom servers"},
    {"id": "faq3", "category": "ai", "text": "we connect llm assistants and automated chatbots into company workflows"},
    {"id": "faq4", "category": "omnichannel", "text": "omnichannel routing unifies voice sms and web chat inside one dashboard"},
    {"id": "faq5", "category": "location", "text": "our engineering office operates from ajah lagos nigeria"},
    {"id": "faq6", "category": "registration", "text": "the enterprise registered with cac in february twenty twenty four"},
    {"id": "faq7", "category": "leadership", "text": "founder onyedika umeh emmanuel leads development and client communication"},
    {"id": "faq8", "category": "market", "text": "solutions are engineered for african startups enterprises and call centers"},
    {"id": "faq9", "category": "onboarding", "text": "new clients share project goals during discovery before sprint planning starts"},
    {"id": "faq10", "category": "support", "text": "technical inquiries go to info email or our lagos phone line"},
]

background = [
    "internet phone calling and pbx routing run on asterisk telecom servers",
    "cloud calling trunks connect office extensions over asterisk telecom servers",
    "smart virtual agents automate customer replies inside company workflows",
    "ai bots answer routine tickets automatically inside company workflows",
    "bespoke business apps and client dashboards launch as web portals",
    "official corporate filing completed with cac for legal compliance",
    "ceo demen talks directly with founders during discovery before sprint planning",
    "unified inbox merges phone text and browser messages inside one dashboard",
]

corpus = [item["text"].split() for item in faqs] + [line.split() for line in background]

model = Word2Vec(
    sentences=corpus,
    vector_size=12,
    window=3,
    min_count=1,
    sg=1,
    epochs=200,
    seed=42,
)


def to_sentence_vector(text, w2v_model):
    vectors = [w2v_model.wv[word] for word in text.split() if word in w2v_model.wv]
    if not vectors:
        return np.zeros(w2v_model.vector_size, dtype=float).tolist()
    return np.mean(vectors, axis=0).tolist()


client = chromadb.Client()
collection = client.create_collection(
    name="dementech_faqs",
    metadata={"hnsw:space": "cosine"},
)

collection.add(
    ids=[item["id"] for item in faqs],
    documents=[item["text"] for item in faqs],
    metadatas=[{"category": item["category"]} for item in faqs],
    embeddings=[to_sentence_vector(item["text"], model) for item in faqs],
)

STOPWORDS = {
    "do", "you", "can", "i", "with", "for", "a", "my",
    "to", "is", "it", "the", "in", "on", "of", "or", "are",
}


def keyword_search(question):
    q_words = set(question.split()) - STOPWORDS
    best_id, best_hits = "none", 0
    for item in faqs:
        f_words = set(item["text"].split()) - STOPWORDS
        hits = len(q_words & f_words)
        if hits > best_hits:
            best_id, best_hits = item["id"], hits
    return best_id, best_hits


MAX_DISTANCE = 0.60


def search_with_fallback(question, max_distance=MAX_DISTANCE):
    query_vec = to_sentence_vector(question, model)
    if not any(query_vec):
        return "I'm not sure, please contact support"

    result = collection.query(query_embeddings=[query_vec], n_results=1)
    best_doc = result["documents"][0][0]
    best_distance = result["distances"][0][0]

    if best_distance > max_distance:
        return "I'm not sure, please contact support"
    return best_doc


questions = [
    "smart virtual agents automate replies",
    "unified inbox browser messages",
    "ajah lagos nigeria office",
    "ceo demen discovery sprint",
    "do you sell laptop chargers",
]

for q in questions:
    vec = to_sentence_vector(q, model)
    res = collection.query(query_embeddings=[vec], n_results=1)
    sem_id = res["ids"][0][0]
    sem_dist = round(res["distances"][0][0], 3)
    kw_id, kw_hits = keyword_search(q)
    fallback = search_with_fallback(q)

    print(f"Q: {q}")
    print(f"  Semantic: {sem_id} (distance={sem_dist}) | Keyword: {kw_id} (hits={kw_hits})")
    print(f"  Fallback output: {fallback}\n")
