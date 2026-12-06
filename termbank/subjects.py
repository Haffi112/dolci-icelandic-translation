"""Íðorðabankinn collections grouped into subject fields.

The model sees the Icelandic collection name next to an English field label, so it
can pick the right sense of a term ("function" is `fall` in mathematics and
`hlutverk` in psychology) without having to know what "Raftækniorðasafn" means.
The same grouping drives the subject stratification in pilot/select_prompts.py.

Codes are `fkdictionary` values from the API dump. A code missing here falls
into "other".
"""

SUBJECT = {
    # medicine and health
    "LAEKN": "medicine", "TANNL": "medicine", "LYFJAFRLYFJASTOFNUN": "medicine",
    "ONAEMI": "medicine", "FARALDSFRAEDI": "medicine", "LYDHEILSA": "medicine",
    "TALMEIN": "medicine",
    # biology
    "LIFORD": "biology", "LIFORD2": "biology", "ERFDAFR": "biology",
    "FLORA": "biology", "FUGLAR": "biology", "SJODYR": "biology",
    "PLANTA": "biology", "VIDUR": "biology", "KRYDD": "biology",
    # mathematics and statistics
    "STAERDFRAEDI": "mathematics", "TOLFR": "mathematics",
    # physics and astronomy
    "EDLISFR": "physics", "STJARNA": "physics", "GEIMVISINDI": "physics",
    "JARDEDLISFRAEDI": "physics",
    # chemistry
    "EFNAFR": "chemistry",
    # computing
    "TOLVUORDSKY": "computing", "TOLVA": "computing", "HUGBUNADUR": "computing",
    "UPPL": "computing", "MALTAEKNI": "computing",
    # engineering and technology
    "RAFT": "engineering", "BILORD": "engineering", "FLUG": "engineering",
    "MALMUR": "engineering", "AL": "engineering", "BYGGUMHVERFISTAEKNI": "engineering",
    "BYGGVERK": "engineering", "VEGORD": "engineering", "STEYPA": "engineering",
    "THOLHONNUN": "engineering", "BRUNATAEKNI": "engineering", "SJOMENN": "engineering",
    # earth and environment
    "LAND": "earth science", "LISA": "earth science", "VO": "earth science",
    "JARDFRAEDI2": "earth science", "JARDFR": "earth science",
    "UMHVERFI": "earth science", "PISCES": "earth science",
    # economics, business, government
    "HAG": "economics", "HAGRANNSOKNIR": "economics", "ENDUR": "economics",
    "VERKST": "economics", "STJORNSYSLA": "economics", "STJRFR": "economics",
    "GJALDMIDLAR": "economics",
    # social sciences, psychology, education
    "SAELA": "social science", "MENNTUNARFR": "social science",
    "FELAGSFR": "social science", "MANNFR": "social science",
    "SATIS1": "social science", "TOMSTUNDIR": "social science",
    "CEDEFOP": "social science", "SAGNFRAEDI": "social science",
    # language and the arts
    "MALFR": "language and arts", "THY": "language and arts",
    "TAKNMALSFRAEDI": "language and arts", "MYNDLIST": "language and arts",
    "LEIKLIST": "language and arts", "ARKITEKT": "language and arts",
    "HANNYRDIR": "language and arts", "LESTRARSAFN": "language and arts",
    "SAMTAL": "language and arts", "TUNGUMAL": "language and arts",
}


def subject(code):
    return SUBJECT.get(code, "other")
