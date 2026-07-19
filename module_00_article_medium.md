---
title: "De l'« Attention Is All You Need » aux World Models : Anatomie complète et Implémentation From Scratch d'un Transformer Causal"
subtitle: "Guide de l'Architecte Hybride pour passer de simple consommateur d'APIs GenAI à concepteur de systèmes d'IA maîtrisés."
author: "Julien Miquel (Senior Data Scientist, Google Cloud)"
target_audience: "Ingénieurs, Data Scientists, MLOps, étudiants en Master 2"
read_time: "15 min"
date: "2026-07-19"
---

# De l'« Attention Is All You Need » aux World Models : Anatomie complète et Implémentation *From Scratch* d'un Transformer Causal

> **"Ce que je ne peux pas créer, je ne le comprends pas."**  
> — Richard Feynman

---

## 1. Introduction : Le Pivot de l'Ingénieur IA

Pendant plus d'une décennie dans l'informatique bancaire d'investissement (Tier-1), le mot d'ordre était le **déterminisme absolu** : du code C++ ou C# optimisé au cycle processeur près, des grilles de calcul déditées au pricing de dérivés, une latence sous la milliseconde et zéro tolérance à l'erreur. Dans ce monde, une fonction appelée avec la même entrée produit rigoureusement la même sortie, 100 % du temps.

Puis est survenue la révolution des modèles d'IA générative.

Aujourd'hui, en tant que Senior Data Scientist chez Google Cloud, je vois quotidiennement des organisations basculer dans le **monde probabiliste**. L'IA générative ne se résume pas à l'envoi d'une requête HTTP vers une API propriétaire et à l'affichage d'une réponse textuelle dans une interface de chat. En production, un ingénieur qui se contente de consommer une API en "boîte noire" s'expose à de graves déconvenances : explosions de coûts VRAM/GPU, latences incontrôlables sur les contextes longs, et hallucinations en cascade.

Pour devenir un **Architecte Hybride** — capable de faire le pont entre la rigueur de l'ingénierie logicielle classique et la flexibilité des LLMs —, il est impératif d'ouvrir le capot. Comprendre la tokenisation, disséquer l'algèbre linéaire de l'auto-attention, analyser la crise du *Cache KV* et construire son propre Transformer décodeur en Python sont les conditions *sine qua non* pour maîtriser les systèmes d'IA de demain.

Cet article vous propose une immersion complète et exhaustive : de la genèse historique des réseaux récurrents aux architectures de modèles de monde latents (**JEPA** / **LeWM**), couplée à l'implémentation PyTorch intégrale d'un Transformer causal sans utiliser les abstractions de haut niveau.

---

## 2. L'Évolution des Architectures : Le Grand Récit (2017 – 2026)

L'IA générative n'est pas née par magie à la fin de l'année 2022. Elle est le fruit d'une convergence scientifique étalée sur plusieurs décennies.

```mermaid
timeline
    title L'Évolution des Architectures NLP & IA Générative
    2014-2016 : Ére Récurrente : RNNs & LSTMs (Traitement séquentiel mot à mot, goulot d'étranglement temporale, disparition du gradient)
    2017 : Le Big Bang : Transformer ("Attention Is All You Need", fin de la récurrence, parallélisation sur GPU)
    2018-2020 : Divergence des Paradigmes : BERT (Encoder-only, NLU, embeddings) & T5 (Encoder-Decoder, Text-to-Text)
    2020-2023 : L'Ascension Générative : GPT-3 & LLaMA (Decoder-only, scaling laws, In-Context Learning)
    2024-2026 : Vers l'AGI & World Models : Le schisme entre rendu de pixels (Sora/Veo) et planification latente Système 2 (JEPA/LeWM)
```

### 2.1. L'ère pré-Transformer : Le Goulot d'Étranglement Sélectif (RNN & LSTM)
Avant 2017, le traitement du langage naturel reposait sur les réseaux de neurones récurrents (**RNN**) et leurs déclinaisons à mémoire (**LSTM**, **GRU**). 
Leur fonctionnement était intrinsèquement séquentiel : pour traiter le mot $t$, le réseau devait attendre le calcul de l'état caché du mot $t-1$.

Cette architecture présentait deux limites majeures en production :
1. **Absence de parallélisation :** Impossible d'exploiter la puissance de calcul massif des GPUs car l'étape $t$ dépend fondamentalement de l'étape $t-1$.
2. **L'oubli du contexte long :** Malgré les portes de mémoire des LSTMs, l'information s'atténuait rapidement sur les séquences de plus de quelques dizaines de mots (phénomène de disparition ou d'explosion du gradient).

### 2.2. 2017 : Le Big Bang – *"Attention Is All You Need"*
L'article fondateur publié par l'équipe de Google Brain et Google Research a balayé la récurrence. En s'appuyant uniquement sur le mécanisme d'**Auto-Attention (Self-Attention)**, le Transformer permet de traiter l'ensemble des tokens d'une phrase en un seul passage matriciel parallèle. Chaque mot peut désormais "interroger" directement n'importe quel autre mot de la séquence, indépendamment de leur distance spatiale.

### 2.3. La Divergence des 3 Paradigmes Originels
À la suite de ce papier fondateur, la recherche s'est scindée en trois grandes familles architecturales, chacune optimisée pour un profil de charge (*workload*) spécifique :

#### 1. Encoder-Only (La famille BERT)
* **Architecture :** Bloc encodeur pur avec attention **bidirectionnelle complète** (aucun masque sur la matrice de scores).
* **Pré-entraînement :** *Masked Language Modeling* (MLM). 15 % des mots sont masqués et le modèle apprend à les deviner via le contexte gauche ET droite.
* **Usage Ingrédient :** NLU (*Natural Language Understanding*), classification de texte, recherche vectorielle denses et extraction d'embeddings.
* **Goulot d'inférence :** Incapable de générer du texte de manière autorégressive efficace.

#### 2. Encoder-Decoder (La famille T5 & BART)
* **Architecture :** Encodeur bidirectionnel couplé à un décodeur causal via un mécanisme d'**attention croisée (Cross-Attention)**.
* **Pré-entraînement :** Transduction *Text-to-Text* unifiée.
* **Usage Ingrédient :** Traduction automatique, résumé de texte conditionné.
* **Goulot d'inférence :** L'orchestration séparée de deux blocs et le stockage simultané des états de l'encodeur et du cache décodeur alourdissent le ratio performance/coût VRAM à très grande échelle.

#### 3. Decoder-Only (GPT, LLaMA, Gemini, DeepSeek)
* **Architecture :** Bloc décodeur pur avec attention **causale masquée** (masque triangulaire inférieur).
* **Pourquoi le Décodeur Pur a gagné l'industrie :**
  1. **L'apprentissage en contexte (*In-Context Learning*) :** Entraîné sur la simple tâche de prédiction du prochain token (*Causal Language Modeling*), l'augmentation de la taille des modèles et des données a révélé des capacités émergentes (raisonnement, zéro-shot, few-shot).
  2. **Scalabilité et Lois d'Échelle (*Scaling Laws*) :** L'empilement uniforme de couches décodeurs identiques s'aligne parfaitement avec les architectures distribuées sur clusters GPU/TPU (Tensor Parallelism).

---

### 2.4. 2024–2026 : Le Schisme des Modèles de Monde (World Models) & la Planification "Système 2"

Dans le paysage actuel de 2026, l'industrie fait face à une limite fondamentale des modèles autorégressifs denses : ils excellent dans la **syntaxe du langage**, mais n'ont aucune intuition inhérente des **lois de la physique** ou de la **causalité temporelle**.

Une divergence majeure oppose désormais deux visions de l'intelligence spatio-temporelle :

```mermaid
graph TD
    subgraph "Camp 1 : Génération de Pixels (Sora, Veo, Cosmos)"
        Input1[Observation x_t] --> PixelGen[Décodeur Dense de Pixels]
        PixelGen --> OutputPixels[Images/Vidéos Brutes Haute-Fréquence]
        OutputPixels -. "Défaut" .-> Hallu[Hallucinations Physiques, Gravité brisée, 100x FLOPs]
    end

    subgraph "Camp 2 : Modèles Latents JEPA / LeWM (Yann LeCun - AMI Labs)"
        Input2[Observation x_t] --> Encoder[Encodeur Abstrait]
        Encoder --> LatentState[État Latent s_t]
        LatentState --> Predictor[Predictor Dynamics s_t+1]
        Action[Action a_t] --> Predictor
        Noise[Incertitude z_t] --> Predictor
        Predictor --> LatentStateNext[État Latent Futur s_t+1]
        LatentStateNext --> Cost[Value Network / Cost System]
        Cost -. "Avantage" .-> System2[Planification Système 2 : 1000s de simulations latentes à <10ms, -95% FLOPs]
    end
```

1. **Le Rendu de Pixels (Espace Visuel Brut) :** Des modèles comme Sora ou Veo tentent de simuler la réalité en générant brute-force la couleur de chaque pixel d'une vidéo. C'est un moteur de rendu d'une qualité visuelle époustouflante, mais qui gaspille d'immenses ressources (FLOPs) à calculer la texture de l'herbe ou le mouvement imprévisible d'une feuille morte, au lieu de modéliser les règles causales élémentaires.
2. **L'Approche Latente (Architectures JEPA & LeWorldModel) :** Portée par Yann LeCun (AMI Labs) et les pionniers des *World Models*, cette approche interdit la génération de pixels. L'observation du monde est projetée dans un **espace latent abstrait** ($s_t = \text{Encoder}(x_t)$). Le modèle prédit l'évolution de la physique uniquement au sein de cet espace latent ($s_{t+1} = \text{Predictor}(s_t, a_t, z_t)$).

> **L'Avantage MLOps & FinOps du Latent :** En supprimant le rendu pixel, l'agent autonome peut exécuter en boucle fermée dans sa propre "pensée latente" des milliers de trajectoires d'actions futures virtuelles via un raisonnement **Système 2 (Kahneman)**, évaluer leur score de coût sécuritaire, et retenir la meilleure décision **avant d'exécuter la moindre action physique**, tout en réduisant de plus de **95 % la consommation de calcul** par rapport aux générateurs visuels.

---

## 3. Sous le Capot : L'Algèbre Linéaire de l'Auto-Attention

Pour comprendre le fonctionnement d'un Transformer causal, examinons l'opération mathématique qui se déroule au cœur de chaque bloc d'attention.

### 3.1. L'Intuition : Un Moteur de Recherche Interne
Pour chaque token de la séquence d'entrée, le modèle projette son vecteur d'embedding initial dans trois espaces distincts via des matrices de poids apprenables ($W_q, W_k, W_v$) :
* **Query ($Q$) :** "Ce que le token cherche à comprendre" (La requête).
* **Key ($K$) :** "Ce que le token propose aux autres comme étiquette de contenu" (La clé).
* **Value ($V$) :** "La représentation sémantique réelle à transmettre" (La valeur).

### 3.2. La Formule décortiquée
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

```mermaid
graph TD
    A[Embedding du Mot x_i] --> Wq(Matrice Wq)
    A --> Wk(Matrice Wk)
    A --> Wv(Matrice Wv)
    
    Wq --> Q[Vecteur Query Q]
    Wk --> K[Vecteur Key K]
    Wv --> V[Vecteur Value V]

    Q -- "Produit Scalaire (QKᵀ)" --> Scores[Scores d'Affinité Bruts]
    K -- "avec tous les K_j" --> Scores
    
    Scores --> Scale["Mise à l'échelle ( / √d_k )"]
    Scale --> CausalMask["Masque Causal ( -∞ sur le futur )"]
    CausalMask --> Softmax["Softmax (Poids d'Attention α)"]
    
    Softmax -- "Somme Pondérée" --> V
    V --> Z[Vecteur Contextualisé Final Z]
```

1. **Produit Scalaire $QK^T$ :** Calcule le score de pertinence entre la requête d'un token $i$ et la clé de tous les tokens $j$. Si $q_i$ et $k_j$ pointent dans la même direction vectorielle, le produit scalaire est élevé.
2. **Mise à l'échelle $1/\sqrt{d_k}$ :** Stabilise les gradients en évitant que le produit scalaire ne prenne des valeurs trop élevées en haute dimension, ce qui saturerait la fonction Softmax.
3. **Softmax :** Convertit les scores d'affinité en une distribution de probabilités (sommant à 1).
4. **Pondération par $V$ :** Le vecteur final $Z_i$ est une combinaison linéaire des vecteurs valeurs $V$, largement dominée par les tokens ayant obtenu les plus grands poids d'attention.

---

### 3.3. L'Anatomie des LLMs Modernes : Vaincre le "Memory Wall" et le Cache KV

Si l'auto-attention est élégante, sa complexité computationnelle et mémoire est de **$O(N^2)$**, où $N$ est la longueur de la séquence. Lors de l'inférence autorégressive (génération mot par mot), recalculer les vecteurs $K$ et $V$ de tous les tokens passés à chaque nouvelle itération est inefficace. On stocke donc ces tenseurs en VRAM : c'est le **KV Cache**.

Sur des contextes de plusieurs milliers de tokens, la taille du KV Cache sature la bande passante mémoire de la VRAM bien avant d'atteindre les limites de calcul brut des GPUs (le fameux *Memory Wall*).

Pour déployer des LLMs modernes en production, l'architecture d'« Attention Is All You Need » a évolué :

| Optimisation | Problème résolu | Mécanisme technique |
| :--- | :--- | :--- |
| **GQA (Grouped-Query Attention)** | Saturation VRAM par le KV Cache | Plusieurs têtes $Q$ partagent une même paire de têtes $K, V$ (ex: 8 têtes $Q$ pour 1 tête $K,V$). Utilisé dans LLaMA 3 et Mistral. |
| **RoPE (Rotary Position Embedding)** | Fenêtre de contexte rigide et position absolue défaillante | Rotation géométrique 2D appliquée aux vecteurs $Q$ et $K$. Le produit scalaire ne dépend plus que de la distance relative $(m-n)$. |
| **RMSNorm** | Temps de calcul de la normalisation | Supprime le calcul de la moyenne de LayerNorm pour ne conserver que la racine carrée de la moyenne des carrés ($\sim 10\%$ de gain de vitesse). |
| **SwiGLU** | Convergence lente des fonctions d'activation | Remplace GeLU dans le MLP par une porte linéaire couplée à Swish ($\text{SwiGLU}(x) = (\text{Swish}(xW) \cdot xV)W_2$). |
| **FlashAttention** | Allers-retours lents avec la VRAM HBM | Algorithme d'attention par blocs (*CUDA Tiling*) calculé en SRAM ultra-rapide. Réduit la complexité mémoire de $O(N^2)$ à $O(N)$. |
| **Sparse MoE (Mixture of Experts)** | Coût d'inférence prohibitif des modèles géants | Découpage du MLP en $E$ experts. Un routeur dynamique (*Gating Network*) n'active que $K$ experts par token (ex: 13B actifs sur 47B paramètres). |

---

## 4. Deep Dive Code : Implémentation From Scratch en PyTorch

Passons à la pratique. Nous allons bâtir un **Transformer Décodeur Causal (Style GPT)** complet en Python avec PyTorch, sans faire appel aux abstractions `nn.Linear`, `nn.MultiheadAttention` ou `nn.Transformer`.

### 4.1. La Grille des Dimensions des Tenseurs
Pour maîtriser l'algèbre linéaire du Transformer, gardez toujours ce tableau de dimensions en référence :

* $B$ : Taille du batch (*Batch Size*)
* $T$ : Longueur de la séquence / Fenêtre de contexte (*Sequence Length*)
* $C$ : Dimension d'embedding du modèle ($d_{\text{model}}$)
* $H$ : Nombre de têtes d'attention (*Number of Heads*)
* $D$ : Dimension par tête ($d_k = C / H$)
* $V$ : Taille du vocabulaire (*Vocabulary Size*)

| Étape de la passe Forward | Shape du Tenseur | Opération PyTorch / Algèbre |
| :--- | :--- | :--- |
| **Token Embedding** | $(B, T, C)$ | Indexation de la matrice $W_e$ de taille $(V, C)$ |
| **Positional Encoding** | $(B, T, C)$ | Addition élément par élément de la matrice sinusoïdale |
| **Projections Q, K, V** | $(B, T, C)$ | `torch.matmul(x, W_q) + b_q` |
| **Scission des Têtes** | $(B, H, T, D)$ | `view(B, T, H, D).transpose(1, 2)` |
| **Matrice de Scores $QK^T$** | $(B, H, T, T)$ | `torch.matmul(Q, K.transpose(-2, -1)) / sqrt(D)` |
| **Masquage Causal** | $(B, H, T, T)$ | `scores.masked_fill(mask == 0, float('-inf'))` |
| **Application Softmax * V** | $(B, H, T, D)$ | `torch.matmul(softmax(scores), V)` |
| **Concaténation des Têtes** | $(B, T, C)$ | `out.transpose(1, 2).contiguous().view(B, T, C)` |
| **Projection MLP (Feed-Forward)** | $(B, T, C)$ | Double projection linéaire avec GeLU intermédiaire |

---

### 4.2. Code Source Complet du Transformer Causal

```python
import math
import torch
import torch.nn as nn

# -----------------------------------------------------------------------------
# 1. Tokenizer Minimaliste au Niveau Mot
# -----------------------------------------------------------------------------
class WordTokenizer:
    def __init__(self, text: str):
        self.vocab = sorted(list(set(text.split())))
        self.vocab_size = len(self.vocab)
        self.word_to_int = {w: i for i, w in enumerate(self.vocab)}
        self.int_to_word = {i: w for i, w in enumerate(self.vocab)}

    def encode(self, text: str) -> list[int]:
        return [self.word_to_int[w] for w in text.split() if w in self.word_to_int]

    def decode(self, ids: list[int]) -> str:
        words = [self.int_to_word[i] for i in ids]
        result = []
        for w in words:
            if w == "." and result:
                result[-1] = result[-1] + "."
            else:
                result.append(w)
        return " ".join(result)

# -----------------------------------------------------------------------------
# 2. Module de Base pour la Gestion Manuelle des Poids (Glorot / Xavier)
# -----------------------------------------------------------------------------
class ManualParameterModule(nn.Module):
    def create_weight(self, in_features: int, out_features: int) -> nn.Parameter:
        limit = math.sqrt(6.0 / (in_features + out_features))
        tensor = torch.empty(in_features, out_features)
        nn.init.uniform_(tensor, -limit, limit)
        return nn.Parameter(tensor)

    def create_bias(self, out_features: int) -> nn.Parameter:
        return nn.Parameter(torch.zeros(out_features))

# -----------------------------------------------------------------------------
# 3. RMSNorm Manuelle (Root Mean Square Normalization)
# -----------------------------------------------------------------------------
class ManualRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Variance calculée sur la dernière dimension (EmbedDim)
        variance = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)
        return x_normed * self.weight

# -----------------------------------------------------------------------------
# 4. Encodage Positionnel Sinusoïdal
# -----------------------------------------------------------------------------
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embed_dim: int, max_seq_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_seq_len, embed_dim)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float) * (-math.log(10000.0) / embed_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]

# -----------------------------------------------------------------------------
# 5. Multi-Head Attention Causale Manuelle avec Masquage -inf
# -----------------------------------------------------------------------------
class ManualCausalMultiHeadAttention(ManualParameterModule):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim doit être divisible par num_heads"

        # Matrices de projections explicites
        self.W_q = self.create_weight(embed_dim, embed_dim)
        self.b_q = self.create_bias(embed_dim)
        self.W_k = self.create_weight(embed_dim, embed_dim)
        self.b_k = self.create_bias(embed_dim)
        self.W_v = self.create_weight(embed_dim, embed_dim)
        self.b_v = self.create_bias(embed_dim)
        self.W_o = self.create_weight(embed_dim, embed_dim)
        self.b_o = self.create_bias(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape

        # 1. Projections matricielles vers Q, K, V
        Q = torch.matmul(x, self.W_q) + self.b_q
        K = torch.matmul(x, self.W_k) + self.b_k
        V = torch.matmul(x, self.W_v) + self.b_v

        # 2. Séparation par têtes d'attention (Batch, NumHeads, SeqLen, HeadDim)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Scores d'attention : Q * K^T / sqrt(head_dim) -> (Batch, NumHeads, SeqLen, SeqLen)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 4. Masque Causal : Remplacement du futur par -inf
        mask = torch.tril(torch.ones((seq_len, seq_len), device=x.device)).view(1, 1, seq_len, seq_len)
        scores = scores.masked_fill(mask == 0, float('-inf'))

        # 5. Softmax pour obtenir la distribution de probabilité
        attention_weights = torch.softmax(scores, dim=-1)

        # 6. Somme pondérée des Valeurs V
        out = torch.matmul(attention_weights, V)

        # 7. Concaténation des têtes
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)

        # 8. Projection linéaire de sortie
        return torch.matmul(out, self.W_o) + self.b_o

# -----------------------------------------------------------------------------
# 6. Multi-Layer Perceptron (MLP / Feed-Forward)
# -----------------------------------------------------------------------------
class ManualMLP(ManualParameterModule):
    def __init__(self, embed_dim: int, intermediate_dim: int):
        super().__init__()
        self.W_1 = self.create_weight(embed_dim, intermediate_dim)
        self.b_1 = self.create_bias(intermediate_dim)
        self.W_2 = self.create_weight(intermediate_dim, embed_dim)
        self.b_2 = self.create_bias(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.matmul(x, self.W_1) + self.b_1
        # GeLU (Gaussian Error Linear Unit) approché
        h = 0.5 * h * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (h + 0.044715 * torch.pow(h, 3))))
        return torch.matmul(h, self.W_2) + self.b_2

# -----------------------------------------------------------------------------
# 7. Bloc de Décodage Pre-LN
# -----------------------------------------------------------------------------
class DecoderBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.norm1 = ManualRMSNorm(embed_dim)
        self.attn = ManualCausalMultiHeadAttention(embed_dim, num_heads)
        self.norm2 = ManualRMSNorm(embed_dim)
        self.mlp = ManualMLP(embed_dim, intermediate_dim=embed_dim * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

# -----------------------------------------------------------------------------
# 8. Transformer Décodeur Global
# -----------------------------------------------------------------------------
class ManualDecoderOnlyTransformer(ManualParameterModule):
    def __init__(self, vocab_size: int, embed_dim: int, num_heads: int, num_layers: int, max_seq_len: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        # Embedding de tokens apprenable
        self.token_embedding = nn.Parameter(torch.empty(vocab_size, embed_dim))
        nn.init.normal_(self.token_embedding, std=0.02)

        self.positional_encoding = SinusoidalPositionalEncoding(embed_dim, max_seq_len)
        self.blocks = nn.ModuleList([DecoderBlock(embed_dim, num_heads) for _ in range(num_layers)])
        self.norm_final = ManualRMSNorm(embed_dim)

        # Partage de poids (Weight Sharing) entre embedding et sortie
        self.W_out = self.token_embedding
        self.b_out = self.create_bias(vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = token_ids.shape
        assert seq_len <= self.max_seq_len, f"Séquence trop longue ({seq_len} > {self.max_seq_len})"

        x = self.token_embedding[token_ids]
        x = self.positional_encoding(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm_final(x)
        logits = torch.matmul(x, self.W_out.transpose(0, 1)) + self.b_out
        return logits

# -----------------------------------------------------------------------------
# 9. Inférence Autorégressive (Génération mot par mot)
# -----------------------------------------------------------------------------
def generate(model, prompt: str, max_new_tokens: int, tokenizer, max_seq_len: int, device) -> str:
    model.eval()
    input_ids = tokenizer.encode(prompt)
    context = torch.tensor([input_ids], dtype=torch.long, device=device)
    generated = list(input_ids)
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            context_cond = context[:, -max_seq_len:]
            logits = model(context_cond)
            # Récupération uniquement du dernier token temporel
            last_token_logits = logits[0, -1, :]
            next_token = torch.argmax(last_token_logits).item()
            
            generated.append(next_token)
            context = torch.cat([context, torch.tensor([[next_token]], device=device)], dim=1)
            
    return tokenizer.decode(generated)
```

---

### 4.3. Analyse de l'Astuce de Causalité ($-\infty$)

Pourquoi appliquons-nous un masque triangulaire de $-\infty$ ?

Imaginons la phrase `"Je suis architecte"` ($T=3$).
Avant le masque, la matrice de scores $QK^T$ est bidirectionnelle (chaque mot voit le futur) :

$$\begin{pmatrix}
\text{Je}\cdot\text{Je} & \text{Je}\cdot\text{suis} & \text{Je}\cdot\text{architecte} \\
\text{suis}\cdot\text{Je} & \text{suis}\cdot\text{suis} & \text{suis}\cdot\text{architecte} \\
\text{architecte}\cdot\text{Je} & \text{architecte}\cdot\text{suis} & \text{architecte}\cdot\text{architecte}
\end{pmatrix}$$

En appliquant la fonction `scores.masked_fill(mask == 0, float('-inf'))`, la partie supérieure stricte est écrasée :

$$\begin{pmatrix}
\text{Je}\cdot\text{Je} & -\infty & -\infty \\
\text{suis}\cdot\text{Je} & \text{suis}\cdot\text{suis} & -\infty \\
\text{architecte}\cdot\text{Je} & \text{architecte}\cdot\text{suis} & \text{architecte}\cdot\text{architecte}
\end{pmatrix}$$

Puisque $e^{-\infty} = 0$, le passage dans la fonction Softmax transforme la première ligne en :
$$\begin{pmatrix} 1.0 & 0.0 & 0.0 \end{pmatrix}$$

Le premier mot `"Je"` a la garantie mathématique absolue de ne recevoir **aucune contribution sémantique** des mots futurs `"suis"` et `"architecte"`. Le modèle est intrinsèquement déterministe et causal.

---

## 5. Contrôler l'Inférence & Le Benchmark du Prompt Engineer

Construire une architecture est une chose ; piloter son inférence en production en est une autre.

### 5.1. Les Paramètres de Décodage
La sortie du modèle fournit des logits vectoriels. Le choix de la distribution de probabilité dépend de trois paramètres :
1. **Temperature ($T$) :** Divise les logits avant Softmax ($z_i / T$).
   * $T \to 0$ : Rend le modèle ultra-déterministe (Greedy Search / Argmax), idéal pour le code et la finance.
   * $T > 1$ : Lisse la distribution et augmente la probabilité des mots rares (créativité).
2. **Top-$K$ :** Restreint l'échantillonnage aux $K$ tokens les plus probables.
3. **Top-$P$ (Nucleus Sampling) :** Sélectionne le sous-ensemble minimal de tokens dont la somme des probabilités cumulées atteint $P$ (ex: $P=0.9$).

---

### 5.2. Les 3 Piliers du Prompt Engineering de Production
Pour obtenir des réponses stables en entreprise, un prompt ne doit jamais être une simple phrase libre. Il doit respecter une structure tripartite :

```
┌──────────────────────────────────────────────────────────┐
│ 1. LE PERSONA (Le Rôle)                                 │
│ "Tu es un ingénieur principal en sécurité logicielle."    │
├──────────────────────────────────────────────────────────┤
│ 2. LE CONTEXTE (Les Données d'Entrée)                     │
│ "Voici le contrat intelligent Solidity à analyser : [...]"│
├──────────────────────────────────────────────────────────┤
│ 3. LA TÂCHE & LE FORMAT DE SORTIE (L'Instruction)        │
│ "Identifie les vulnérabilités. Réponds uniquement sous  │
│ forme de tableau JSON strict au schéma {vuln, severity}."│
└──────────────────────────────────────────────────────────┘
```

---

### 5.3. Grille de Benchmark du Prompt Engineer

Pour évaluer la performance de vos modèles (par exemple **LLaMA 3 70B**, **Gemini 1.5 Flash**, **DeepSeek V3**), utilisez la méthodologie comparative mise en place dans notre programme de formation :

| Modèle | Tâche évaluée | Stratégie de Prompt | Résultat Obtenu | Score (1-5) | Analyse Forensique |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemini 1.5 Flash** | Raisonnement Logique (LSAT) | Zero-Shot simple | Échec à l'étape 3 | 2/5 | Sauts de conclusion prématurés |
| **Gemini 1.5 Flash** | Raisonnement Logique (LSAT) | Chain-of-Thought (*Step-by-step*) | Succès complet | 5/5 | La décomposition force la cohérence |
| **LLaMA 3 70B** | Extraction JSON Complexe | Few-Shot (3 exemples) | JSON 100 % valide | 5/5 | Respect parfait de la syntaxe demandée |
| **DeepSeek V3** | Créativité Contrainte (Haïku) | System Prompt Stricte | Conforme aux 17 syllabes | 4/5 | Léger écart de rime mais métrique exacte |

---

## 6. Laboratoire Interactif & Conclusion

Pour visualiser en direct l'impact de la température et la manière dont chaque token interroge les autres, nous avons conçu un **Widget d'Attention Interactive** en HTML/JS pur.

```html
<!-- Extrait du composant de visualisation interactive (module_00_widget.html) -->
<iframe src="./module_00_widget.html" width="100%" height="600px" style="border:none; border-radius:12px;"></iframe>
```

### Ce qu'il faut retenir pour votre pratique d'Architecte IA :
1. **L'Auto-Attention** repose sur le croisement vectoriel $QK^T$ normalisé par Softmax et pondéré par $V$.
2. **Le Décodeur Causal Pur** domine le marché grâce à la simplicité du pré-entraînement autorégressif et sa scalabilité prévisible.
3. **Le Cache KV, GQA et FlashAttention** sont les invariants techniques majeurs ayant débloqué l'inférence sur contextes longs.
4. **L'Avenir de l'AGI** réside dans le passage des générateurs de pixels aux **World Models Latents (JEPA / LeWM)**, capables de planifier en Système 2 tout en économisant 95 % des FLOPs.

En maîtrisant la chaîne complète — de l'algèbre linéaire PyTorch jusqu'à l'orchestration système —, vous ne subissez plus l'IA générative : vous la concevez.

---

### Ressources & Code Source
* Code source complet et scripts d'entraînement : [course_genie_logiciel_ia/module_00_demo_transformer.py](file:///Users/julienmiquel/dev/teaching/course_genie_logiciel_ia/module_00_demo_transformer.py)
* Annexe théorique approfondie : [course_genie_logiciel_ia/module_00_fondamentaux_theory.md](file:///Users/julienmiquel/dev/teaching/course_genie_logiciel_ia/module_00_fondamentaux_theory.md)
* Widget d'attention interactif : [course_genie_logiciel_ia/module_00_widget.html](file:///Users/julienmiquel/dev/teaching/course_genie_logiciel_ia/module_00_widget.html)
