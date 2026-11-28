"""Séance 1 : premier appel au LLM local (Ollama) avec le SDK openai."""
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")  # Ollama n'exige pas de vraie clé
MODELE = "qwen2.5:7b"

ROLE = (
    "Tu es un analyste financier spécialisé dans les banques françaises. "
    "Réponds en français, de façon courte et précise (3 phrases maximum). "
    "Si tu n'es pas sûr d'un chiffre, dis-le clairement."
)


def demander(question: str, temperature: float = 0.0) -> str:
    reponse = client.chat.completions.create(
        model=MODELE,
        temperature=temperature,
        messages=[
            {"role": "system", "content": ROLE},
            {"role": "user", "content": question},
        ],
    )
    # Tokens : unités de texte (morceaux de mots) lues en entrée et produites en sortie
    usage = reponse.usage
    print(f"  [tokens lus : {usage.prompt_tokens}, tokens produits : {usage.completion_tokens}]")
    return reponse.choices[0].message.content


if __name__ == "__main__":
    print("=== 1. Une question de cours ===")
    print(demander("Qu'est-ce que le ratio CET1 ?"))

    question = "Cite trois risques auxquels une banque est exposée."
    for temperature in (0.0, 1.0):
        print(f"\n=== 2. Même question, 3 fois, température = {temperature} ===")
        for i in range(3):
            print(f"Essai {i + 1} : {demander(question, temperature)}")

    print("\n=== 3. Un chiffre précis et récent ===")
    print(demander("Quel est le ratio CET1 de la Société Générale fin 2025 ?"))
