//! General Portuguese -> English software engineering lexical expansion.
//!
//! Enables Portuguese natural-language code questions to retrieve English source
//! symbols, comments, and identifiers with zero extra model RAM and < 0.05 ms latency.
//! Works by normalizing Portuguese inflections (plurals, verb conjugations, participles,
//! gender suffixes) to canonical stems and expanding to standard English CS/code terms.

/// Expand a folded (lowercase, accent-free) Portuguese word to general English code terms.
pub(crate) fn pt_to_en_terms(word: &str) -> Vec<&'static str> {
    let mut out = Vec::new();
    let mut push_all = |terms: &[&'static str]| {
        for &t in terms {
            if !out.contains(&t) {
                out.push(t);
            }
        }
    };

    // 1. Direct lookup on exact folded word
    if let Some(terms) = lookup_pt_root(word) {
        push_all(terms);
    }

    // 2. General Portuguese inflection normalization -> stem lookup
    for stem in pt_inflection_stems(word) {
        if let Some(terms) = lookup_pt_root(&stem) {
            push_all(terms);
        }
    }

    out
}

fn pt_inflection_stems(word: &str) -> Vec<String> {
    let mut stems = Vec::new();
    if word.len() < 4 || !word.is_ascii() {
        return stems;
    }
    let mut add = |s: String| {
        if s.len() >= 3 && s != word && !stems.contains(&s) {
            stems.push(s);
        }
    };

    // Plurals & nominal suffixes
    if let Some(base) = word.strip_suffix("coes") {
        add(format!("{base}cao"));
        add(base.to_owned());
    } else if let Some(base) = word.strip_suffix("soes") {
        add(format!("{base}sao"));
        add(base.to_owned());
    } else if let Some(base) = word.strip_suffix("oes") {
        add(format!("{base}ao"));
        add(base.to_owned());
    } else if let Some(base) = word.strip_suffix("eis") {
        add(format!("{base}el"));
    } else if let Some(base) = word.strip_suffix("ais") {
        add(format!("{base}al"));
    } else if let Some(base) = word.strip_suffix("is") {
        add(format!("{base}il"));
    } else if let Some(base) = word.strip_suffix("es") {
        add(base.to_owned());
        add(format!("{base}e"));
    } else if let Some(base) = word.strip_suffix('s') {
        add(base.to_owned());
    }

    // Adverbs
    if let Some(base) = word.strip_suffix("mente") {
        add(base.to_owned());
    }

    // Participles, gerunds, and common verb endings
    for suf in [
        "ados", "adas", "idos", "idas", "ado", "ada", "ido", "ida", "ando", "endo", "indo", "aram",
        "eram", "iram", "am", "em", "ar", "er", "ir",
    ] {
        if let Some(base) = word.strip_suffix(suf) {
            if base.len() >= 3 {
                add(base.to_owned());
                add(format!("{base}ar"));
                add(format!("{base}er"));
                add(format!("{base}ir"));
                add(format!("{base}a"));
                add(format!("{base}o"));
            }
        }
    }

    // Gendered adjective/noun endings (-a / -o)
    if let Some(base) = word.strip_suffix('a') {
        add(format!("{base}o"));
        add(base.to_owned());
    } else if let Some(base) = word.strip_suffix('o') {
        add(format!("{base}a"));
        add(base.to_owned());
    }

    stems
}

fn lookup_pt_root(w: &str) -> Option<&'static [&'static str]> {
    let terms: &'static [&'static str] = match w {
        // Computation, math, algorithms & layout
        "calculo" | "calcular" | "calcul" | "computar" | "comput" => {
            &["compute", "calculate", "layout", "positions"]
        }
        "posicao" | "posicoes" | "posic" => &["position", "positions", "layout", "point", "coord"],
        "coordenada" | "coordenadas" => &["coord", "coordinates", "point", "position"],
        "layout" | "disposicao" | "arranjo" => &["layout", "positions", "arrange"],
        "forca" | "forcas" => &["force", "repel", "pull", "spring"],
        "distancia" | "raio" => &["distance", "radius", "bounds"],
        "ordenacao" | "ordenar" | "ordena" | "ranking" => &["rank", "ranking", "sort", "score"],
        "pontuacao" | "peso" | "pesos" => &["score", "weight", "weights"],
        "similaridade" | "semelhanca" => &["similarity", "cosine", "fuzzy", "match"],
        "entropia" => &["entropy", "shannon"],
        "proporcao" => &["ratio", "proportion"],

        // Graphs, vaults, notes, links, documents
        "grafo" => &["graph", "node", "edge", "layout"],
        "nota" | "notas" => &["note", "notes", "node", "nodes"],
        "no" | "nos" | "vertice" => &["node", "nodes"],
        "aresta" | "arestas" | "ligacao" | "ligacoes" => &["edge", "edges", "link", "links"],
        "orfa" | "orfas" | "orfao" | "isolada" | "isolado" => &["orphan", "orphans"],
        "higiene" | "limpeza" => &["hygiene", "clean", "cleanup"],
        "sugestao" | "sugestoes" => &["suggestion", "suggestions"],
        "desenho" | "desenhar" | "desenh" | "renderizar" | "renderiz" | "exibir" | "mostrar" => {
            &["draw", "render", "canvas", "view", "display", "graph"]
        }
        "tela" | "painel" | "janela" | "interface" => &["view", "panel", "canvas", "screen", "ui"],
        "documento" | "documentos" => &["document", "documents", "doc", "docs"],
        "pasta" | "pastas" | "diretorio" | "diretorios" => {
            &["folder", "directory", "dir", "documents", "path"]
        }
        "caminho" | "caminhos" => &["path", "paths", "route"],
        "texto" | "conteudo" | "trecho" | "trechos" => {
            &["text", "content", "snippet", "excerpt", "body"]
        }
        "titulo" | "cabecalho" | "cabecalhos" => &["title", "header", "headers", "heading"],
        "bloco" | "blocos" => &["block", "fenced", "chunk"],
        "atalho" | "apelido" | "apelidos" => &["alias", "aliases", "shortcut"],

        // Limits, defaults, time, TTL, expiry, caching
        "maximo" | "maxima" | "teto" => &["max", "maximum", "limit", "cap", "most"],
        "minimo" | "minima" | "piso" => &["min", "minimum", "floor"],
        "limite" | "limites" | "cota" => &["limit", "cap", "max", "budget", "quota"],
        "padrao" | "padroes" | "default" => &["default", "defaults"],
        "constante" | "constantes" => &["const", "constant", "default", "limit"],
        "definir" | "defin" | "configurar" | "configuracao" => {
            &["define", "const", "limit", "default", "config", "set"]
        }
        "tempo" | "duracao" | "prazo" | "validade" | "vida" => {
            &["ttl", "seconds", "duration", "expire", "expires", "timeout"]
        }
        "expirar" | "expir" | "expiracao" | "vencer" | "vencimento" => {
            &["expire", "expires", "expired", "expiry", "ttl"]
        }
        "valer" | "valido" | "valida" | "vale" => &["ttl", "valid", "expire", "expires", "live"],
        "segundo" | "segundos" | "minuto" | "minutos" | "hora" | "horas" | "dia" | "dias" => {
            &["seconds", "minutes", "hours", "days", "ttl", "duration"]
        }
        "resposta" | "respostas" => &["response", "reply", "answer", "cache"],
        "economizado" | "economizar" | "economia" | "poupado" => {
            &["saved", "savings", "estimated", "tokens"]
        }
        "orcamento" => &["budget", "token", "limit"],
        "armazenar" | "armazen" | "guardar" | "salvar" | "salv" | "gravar" | "grav" => {
            &["store", "save", "put", "persist", "record", "write"]
        }
        "carregar" | "carreg" | "ler" | "leitura" => &["load", "read", "fetch", "parse"],

        // Agents, onboarding, installation, discovery, environment
        "agente" | "agentes" => &["agent", "agents", "peer", "worker", "ecosystem"],
        "instalado" | "instalar" | "instal" => &["installed", "install", "detect", "ecosystem"],
        "encontrar" | "encontr" | "descobrir" | "descobr" | "detectar" | "detect" => {
            &["detect", "discover", "discovery", "find", "resolve", "scan"]
        }
        "computador" | "maquina" | "dispositivo" | "local" => {
            &["local", "machine", "device", "computer", "binaries"]
        }
        "ecossistema" | "ferramenta" | "ferramentas" | "binario" | "binarios" => {
            &["ecosystem", "tool", "tools", "binary", "binaries", "cli"]
        }
        "orquestrador" | "planejador" | "plano" | "planos" => {
            &["orchestrator", "plan", "card", "recommend", "routing"]
        }
        "recomendar" | "recomend" | "recomendacao" | "escolher" | "decidir" | "decid" => &[
            "recommend",
            "recommendation",
            "choose",
            "select",
            "decide",
            "routing",
        ],
        "ocupado" | "sobrecarregado" | "carga" => &["busy", "load", "loaded", "overloaded"],
        "livre" | "ocioso" | "disponivel" => &["idle", "free", "fallback"],
        "substituir" | "substitu" | "trocar" | "troc" => {
            &["replace", "fallback", "alternative", "idle", "switch"]
        }
        "executar" | "execut" | "execucao" | "rodar" => {
            &["run", "execute", "execution", "turn", "submit"]
        }
        "sessao" | "sessoes" | "conversa" | "historico" => {
            &["session", "sessions", "turn", "history", "transcript"]
        }

        // Security, secrets, privacy, auth, pairing, networking
        "segredo" | "segredos" | "chave" | "chaves" | "credencial" | "credenciais" | "senha" => &[
            "secret",
            "secrets",
            "key",
            "keychain",
            "credential",
            "vault",
        ],
        "privacidade" | "protecao" | "protecoes" | "proteger" | "proteg" | "impedir" | "imped" => {
            &[
                "privacy",
                "protected",
                "guard",
                "redact",
                "scrub",
                "vault",
                "firewall",
            ]
        }
        "vazar" | "vazamento" | "vaz" => &[
            "leak",
            "redact",
            "scrub",
            "scrubber",
            "privacy",
            "sensitive",
            "vault",
        ],
        "mascara" | "mascarar" | "mascar" | "limpar" | "limp" | "sanitizar" | "censurar" => {
            &["redact", "mask", "scrub", "clean", "sanitize"]
        }
        "pareamento" | "parear" | "emparelhar" => &["pairing", "pair", "enroll", "invitation"],
        "convite" | "convites" => &["invitation", "invite", "pairing"],
        "revogado" | "revogar" | "revog" | "revogacao" => &["revoked", "revoke", "revocations"],
        "rejeitar" | "rejeit" | "recusar" | "bloquear" | "negar" => {
            &["reject", "deny", "denied", "invalid", "untrusted", "forbid"]
        }
        "endereco" | "enderecos" => &["address", "host", "ip", "socket", "endpoint"],
        "publico" | "publica" => &["public", "private"],
        "privado" | "privada" => &["private", "local"],
        "conexao" | "conexoes" | "rede" => &["connection", "connect", "network", "host", "stream"],
        "cair" | "queda" | "oscilar" | "oscil" | "desconectar" | "perder" => &[
            "drop",
            "lost",
            "losing",
            "unreachable",
            "reconnect",
            "retry",
            "replay",
        ],
        "acompanhar" | "acompanh" | "seguir" | "fluxo" => {
            &["follow", "stream", "events", "cursor", "poll"]
        }
        "duplicado" | "duplicar" | "repetido" | "repetir" | "duas" => {
            &["duplicate", "idempotency", "replay", "repeated"]
        }

        // Indexing, parsing, databases, telemetry, sync, import
        "indexacao" | "indexar" | "index" | "indice" => &["index", "indexing", "indexed"],
        "extrair" | "extra" | "extracao" | "analisar" => &["extract", "parse", "parser", "scan"],
        "simbolo" | "simbolos" => &["symbol", "symbols", "ast"],
        "busca" | "buscar" | "pesquisa" | "pesquisar" | "consulta" | "consultar" => {
            &["search", "query", "lookup", "retrieve", "retrieval"]
        }
        "hibrida" | "hibrido" | "fusao" | "fundir" => &["hybrid", "fuse", "rrf"],
        "telemetria" | "metrica" | "metricas" | "estatistica" | "estatisticas" => {
            &["telemetry", "metrics", "stats"]
        }
        "chamada" | "chamadas" => &["call", "calls", "tool", "event", "record"],
        "comando" | "comandos" => &["command", "commands", "cli", "subcommands"],
        "capacidade" | "capacidades" => &["capabilities", "capability"],
        "banco" | "tabela" | "tabelas" | "coluna" | "colunas" => {
            &["table", "tables", "schema", "sqlite", "column", "db"]
        }
        "contato" | "contatos" | "empresa" | "empresas" => {
            &["contact", "contacts", "company", "companies"]
        }
        "representante" | "representantes" | "venda" | "vendas" | "entrega" | "diaria" => &[
            "sales",
            "representative",
            "representatives",
            "delivery",
            "daily",
        ],
        "cruzar" | "cruz" | "importar" | "import" | "exportar" | "export" => {
            &["import", "export", "merge", "match", "sync"]
        }
        "sincronizacao" | "sincronizar" | "sincron" => &["sync", "synchronize", "refresh"],
        "trava" | "travar" | "bloqueio" | "exclusivo" => &["lock", "acquire", "flock", "fcntl"],
        "reconciliacao" | "reconciliar" | "reconcil" | "pausa" | "pausas" => {
            &["reconcile", "reconciliation", "pause", "pauses", "bussola"]
        }
        "erro" | "erros" | "falha" | "falhas" | "aviso" | "avisos" => {
            &["error", "failure", "warning", "warnings", "diagnose"]
        }
        "decodificar" | "decodific" | "invalido" | "invalida" | "corrompido" => {
            &["decode", "lossy", "invalid", "utf8", "replacement"]
        }
        "filtrar" | "filtr" | "perfil" | "perfis" => &["filter", "profile", "minimal"],
        "entrada" => &["input", "entry", "ingress"],
        "saida" => &["output", "exit", "egress"],
        "motor" => &["engine", "runtime", "core"],
        "ponte" => &["bridge", "adapter"],
        "disco" => &["disk", "file", "cache", "persist"],
        "incremental" => &["incremental", "cache", "fingerprint"],
        "lista" | "listar" => &["list", "enumerate"],
        _ => return None,
    };
    Some(terms)
}
