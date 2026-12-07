"""مولّد تلقائياً — مكتبة minisom لـ APL.

مكتبة minisom للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية minisom، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

MINISOM_FUNCS = {
    "مينيسوم_تيست_مينيسوم": "minisom.TestMinisom",
    "مينيسوم_تيست_مينيسوم_تيست_اسيمبتوتيك_ديكي_فونكتيون": "minisom.TestMinisom.test_asymptotic_decay_function",
    "مينيسوم_تيست_مينيسوم_تيست_اكتيفاتيون_ريبونس": "minisom.TestMinisom.test_activation_reponse",
    "مينيسوم_تيست_مينيسوم_تيست_بكا_ويغتس_ينيت": "minisom.TestMinisom.test_pca_weights_init",
    "مينيسوم_تيست_مينيسوم_تيست_بوبل": "minisom.TestMinisom.test_bubble",
    "مينيسوم_تيست_مينيسوم_تيست_بيكلينج": "minisom.TestMinisom.test_pickling",
    "مينيسوم_تيست_مينيسوم_تيست_تريانجل": "minisom.TestMinisom.test_triangle",
    "مينيسوم_تيست_مينيسوم_تيست_ترين_باتش": "minisom.TestMinisom.test_train_batch",
    "مينيسوم_تيست_مينيسوم_تيست_ترين_باتش_وفلين": "minisom.TestMinisom.test_train_batch_offline",
    "مينيسوم_تيست_مينيسوم_تيست_ترين_باتش_وفلين_عشوائي_سيد": "minisom.TestMinisom.test_train_batch_offline_random_seed",
    "مينيسوم_تيست_مينيسوم_تيست_ترين_باتش_وفلين_كونفيرجينك": "minisom.TestMinisom.test_train_batch_offline_convergence",
    "مينيسوم_تيست_مينيسوم_تيست_ترين_ثابت_بوينتس": "minisom.TestMinisom.test_train_fixed_points",
    "مينيسوم_تيست_مينيسوم_تيست_ترين_عشوائي": "minisom.TestMinisom.test_train_random",
    "مينيسوم_تيست_مينيسوم_تيست_ترين_وس_يبوتشس": "minisom.TestMinisom.test_train_use_epochs",
    "مينيسوم_تيست_مينيسوم_تيست_تشيبيشيف_ديستانك": "minisom.TestMinisom.test_chebyshev_distance",
    "مينيسوم_تيست_مينيسوم_تيست_تشيك_ينبوت_طول": "minisom.TestMinisom.test_check_input_len",
    "مينيسوم_تيست_مينيسوم_تيست_توبوجرافيك_خطأ": "minisom.TestMinisom.test_topographic_error",
    "مينيسوم_تيست_مينيسوم_تيست_جاوسيان": "minisom.TestMinisom.test_gaussian",
    "مينيسوم_تيست_مينيسوم_تيست_ديستانك_طبّق": "minisom.TestMinisom.test_distance_map",
    "مينيسوم_تيست_مينيسوم_تيست_ديستانك_فروم_ويغتس": "minisom.TestMinisom.test_distance_from_weights",
    "مينيسوم_تيست_مينيسوم_تيست_ديستورتيون_ميسور": "minisom.TestMinisom.test_distortion_measure",
    "مينيسوم_تيست_مينيسوم_تيست_ديكي_فونكتيون_قيمة": "minisom.TestMinisom.test_decay_function_value",
    "مينيسوم_تيست_مينيسوم_تيست_سيجما_ديكي_فونكتيون_قيمة": "minisom.TestMinisom.test_sigma_decay_function_value",
    "مينيسوم_تيست_مينيسوم_تيست_عشوائي_سيد": "minisom.TestMinisom.test_random_seed",
    "مينيسوم_تيست_مينيسوم_تيست_عشوائي_ويغتس_ينيت": "minisom.TestMinisom.test_random_weights_init",
    "مينيسوم_تيست_مينيسوم_تيست_فاست_نورم": "minisom.TestMinisom.test_fast_norm",
    "مينيسوم_تيست_مينيسوم_تيست_فعّل": "minisom.TestMinisom.test_activate",
    "مينيسوم_تيست_مينيسوم_تيست_كالابل_اكتيفاتيون_ديستانك": "minisom.TestMinisom.test_callable_activation_distance",
    "مينيسوم_تيست_مينيسوم_تيست_كوانتيزاتيون": "minisom.TestMinisom.test_quantization",
    "مينيسوم_تيست_مينيسوم_تيست_كوانتيزاتيون_خطأ": "minisom.TestMinisom.test_quantization_error",
    "مينيسوم_تيست_مينيسوم_تيست_كوسين_ديستانك": "minisom.TestMinisom.test_cosine_distance",
    "مينيسوم_تيست_مينيسوم_تيست_لابيلس_طبّق": "minisom.TestMinisom.test_labels_map",
    "مينيسوم_تيست_مينيسوم_تيست_لينير_ديكي_إلى_زيرو_فونكتيون": "minisom.TestMinisom.test_linear_decay_to_zero_function",
    "مينيسوم_تيست_مينيسوم_تيست_لينير_ديكي_إلى_واحد_فونكتيون": "minisom.TestMinisom.test_linear_decay_to_one_function",
    "مينيسوم_تيست_مينيسوم_تيست_مانهاتان_ديستانك": "minisom.TestMinisom.test_manhattan_distance",
    "مينيسوم_تيست_مينيسوم_تيست_ميكسيكان_هات": "minisom.TestMinisom.test_mexican_hat",
    "مينيسوم_تيست_مينيسوم_تيست_هيكساجونال_توبوجرافيك_خطأ": "minisom.TestMinisom.test_hexagonal_topographic_error",
    "مينيسوم_تيست_مينيسوم_تيست_وس_يبوتشس_فاريابليس": "minisom.TestMinisom.test_use_epochs_variables",
    "مينيسوم_تيست_مينيسوم_تيست_ونافيلابل_ديستانك_فونكتيون": "minisom.TestMinisom.test_unavailable_distance_function",
    "مينيسوم_تيست_مينيسوم_تيست_ونافيلابل_نيغ_فونكتيون": "minisom.TestMinisom.test_unavailable_neigh_function",
    "مينيسوم_تيست_مينيسوم_تيست_وين_طبّق": "minisom.TestMinisom.test_win_map",
    "مينيسوم_تيست_مينيسوم_تيست_وين_طبّق_ينديسيس": "minisom.TestMinisom.test_win_map_indices",
    "مينيسوم_تيست_مينيسوم_تيست_ينفيرس_ديكي_إلى_زيرو_فونكتيون": "minisom.TestMinisom.test_inverse_decay_to_zero_function",
    "مينيسوم_تيست_مينيسوم_تيست_ينفيرس_ديكي_إلى_واحد_فونكتيون": "minisom.TestMinisom.test_inverse_decay_to_one_function",
    "مينيسوم_تيست_مينيسوم_تيست_يوكليدين_ديستانك": "minisom.TestMinisom.test_euclidean_distance",
    "مينيسوم_تيست_مينيسوم_ضبط_وب": "minisom.TestMinisom.setUp",
    "مينيسوم_فاست_نورم": "minisom.fast_norm",
    "مينيسوم_ميني_سوم": "minisom.MiniSom",
    "مينيسوم_ميني_سوم_اكتيفاتيون_ريسبونس": "minisom.MiniSom.activation_response",
    "مينيسوم_ميني_سوم_بكا_ويغتس_ينيت": "minisom.MiniSom.pca_weights_init",
    "مينيسوم_ميني_سوم_ترين": "minisom.MiniSom.train",
    "مينيسوم_ميني_سوم_ترين_باتش": "minisom.MiniSom.train_batch",
    "مينيسوم_ميني_سوم_ترين_باتش_وفلين": "minisom.MiniSom.train_batch_offline",
    "مينيسوم_ميني_سوم_ترين_عشوائي": "minisom.MiniSom.train_random",
    "مينيسوم_ميني_سوم_توبوجرافيك_خطأ": "minisom.MiniSom.topographic_error",
    "مينيسوم_ميني_سوم_جلب_ويغتس": "minisom.MiniSom.get_weights",
    "مينيسوم_ميني_سوم_جلب_يوكليدين_كورديناتيس": "minisom.MiniSom.get_euclidean_coordinates",
    "مينيسوم_ميني_سوم_حدّث": "minisom.MiniSom.update",
    "مينيسوم_ميني_سوم_ديستانك_طبّق": "minisom.MiniSom.distance_map",
    "مينيسوم_ميني_سوم_ديستورتيون_ميسور": "minisom.MiniSom.distortion_measure",
    "مينيسوم_ميني_سوم_عشوائي_ويغتس_ينيت": "minisom.MiniSom.random_weights_init",
    "مينيسوم_ميني_سوم_فعّل": "minisom.MiniSom.activate",
    "مينيسوم_ميني_سوم_كوانتيزاتيون": "minisom.MiniSom.quantization",
    "مينيسوم_ميني_سوم_كوانتيزاتيون_خطأ": "minisom.MiniSom.quantization_error",
    "مينيسوم_ميني_سوم_كونفيرت_طبّق_إلى_يوكليدين": "minisom.MiniSom.convert_map_to_euclidean",
    "مينيسوم_ميني_سوم_لابيلس_طبّق": "minisom.MiniSom.labels_map",
    "مينيسوم_ميني_سوم_وين_طبّق": "minisom.MiniSom.win_map",
    "مينيسوم_ميني_سوم_وينير": "minisom.MiniSom.winner",
}

MINISOM_CONSTS = {
    "مينيسوم_ميني_سوم_Y_HEX_CONV_عامل": "minisom.MiniSom.Y_HEX_CONV_FACTOR",
}

IMPORT_MODULES = ['minisom']
IMPORT_CHECK = r"(?<![\w.])(?:minisom)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

MINISOM_HELP = [
    "# minisom - مكتبة minisom للغة APL",
]

_MINISOM_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _minisom_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in MINISOM_CONSTS:
        return MINISOM_CONSTS[word]
    if word in MINISOM_FUNCS:
        return MINISOM_FUNCS[word] + (open_paren or "")
    return match.group(0)


def MINISOM_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _MINISOM_TOKEN.sub(_minisom_replace, text)
