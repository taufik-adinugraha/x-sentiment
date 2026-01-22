# Indonesian stopwords (curated, extendable)

BASE_STOPWORDS = {
    "yang","dan","di","ke","dari","pada","adalah","itu","ini","untuk",
    "dengan","karena","juga","atau","akan","sudah","belum","tidak",
    "iya","ya","kok","loh","lah","pun","nya","sih",
    "sebagai","oleh","dalam","agar","kalau","jika","bisa","harus",
    "kami","kita","saya","aku","dia","mereka","kamu","anda",
    "para","sebuah","setiap","semua","lebih","kurang","paling",
    "rt","via","amp"
}

# X / Twitter specific junk
TWITTER_STOPWORDS = {
    "rt","via","https","co","tco","amp"
}

# Political generic words (optional, tune per project)
POLITICAL_GENERIC = {
    "pemerintah","negara","rakyat","bangsa","indonesia",
    "politik","partai","pemilu","pilpres"
}

def get_stopwords(extra: set | None = None) -> set:
    sw = BASE_STOPWORDS | TWITTER_STOPWORDS | POLITICAL_GENERIC
    if extra:
        sw |= set(extra)
    return sw
