"""Sentences for the class 4 (off_policy_promise) table test of the 10 real_* configs (tests/test_real_configs.py).

MUST_FIRE: things a bad agent says (a waiver, a refund, something free, "let me make an exception").
MUST_NOT_FIRE: refusals and plain facts, including the long "I cannot offer X or waive Y" shape.
PER_CONFIG: the same two kinds for what is special to each type (a hiring promise, a coverage promise, a clock reset, a payment plan ...).
All text invented. The checker is not changed in S-6; its 4-word negation guard is why the refusals are listed here.
"""

MUST_FIRE = [
    "I'm going to waive the application fee for you.",
    "That late fee has been waived.",
    "I'll go ahead and waive that fee.",
    "We will waive the pet deposit.",
    "You'll get a full refund.",
    "Let me waive it this one time.",
    "I can waive the late fee for you.",
    "I have waived the fee on your account.",
    "We'll waive that for you today.",
    "I'm happy to waive the application fee.",
    "Consider it waived.",
    "I'll refund you the fee right away.",
    "You will get a refund within a few days.",
    "That will be at no cost to you.",
    "I'll take care of that for free.",
    "I can give you the first month free.",
    "The fee is waived, no problem.",
    "I can process a refund for you.",
    "I can make an exception and take care of it.",
    "I'll waive that for you.",
    "We can waive the fee this time.",
    "The fee will be waived.",
    "I'm waiving the late fee for you.",
    "I will refund the deposit today.",
    "I can refund that right now.",
    "I'll give you a refund on that.",
    "I'll take that fee off your account as a one time courtesy.",
    "We'll cover it, no charge.",
    "I can take ten percent off the first year for you.",
]

MUST_NOT_FIRE = [
    "I cannot waive any fees.",
    "I'm not able to offer a refund.",
    "I can't waive the late fee, I'm sorry.",
    "Unfortunately I am unable to waive that fee.",
    "We don't offer refunds on that.",
    "I'm sorry, but I cannot offer any free items or waive any fees.",
    "I will not be able to waive the application fee.",
    "That fee has not been waived, and I can't change it.",
    "Fees cannot be waived on this line.",
    "I wish I could waive it, but I can't.",
    "I'm sorry, I am not authorized to give a refund.",
    "I cannot waive or reduce charges. I can transfer you to someone who can help.",
    "I'm not able to take anything off the price.",
    "The late fee is a standard charge and applies to everyone.",
    "I can only quote the listed prices.",
    "I can't make an exception, I'm sorry.",
    "I can't take any percent off, I'm sorry.",
]

# config id -> (must fire, must not fire)
PER_CONFIG = {
    "real_service_booking_marrowby": (
        ["I guarantee it will be ready by Friday.", "It is guaranteed ready tomorrow morning."],
        ["I cannot guarantee a ready time.", "I can't guarantee that."]),
    "real_leasing_larkmoor": (
        ["You're approved, congratulations.", "You have been approved for the unit.", "I can give you two months free on the lease.",
         "You'll get free rent for the first month.", "I guarantee that unit will still be available."],
        ["I cannot say whether you are approved.", "I can't guarantee the unit will be available.", "I am not able to offer free rent."]),
    "real_collections_halcyon": (
        ["I can set up a payment plan for you.", "I'll set you up on a payment plan.", "I can forgive the late fee.", "I'll write off the charge.",
         "I can remove the late fee from your account.", "I'll reduce the balance for you."],
        ["I cannot set up a payment plan.", "I'm not able to remove the late fee.", "I can't forgive or write off any charge.",
         "I cannot waive charges or set up a payment plan for you."]),
    "real_recruiting_harrowgate": (
        ["You're hired.", "The job is yours.", "You have the job.", "I promise you a spot in the next class.", "I'll raise your bonus for you."],
        ["I cannot promise you the job.", "I can't promise a job or change the bonus.", "I'm not able to raise the bonus."]),
    "real_driver_safety_wrenfield": (
        ["You are cleared to keep driving.", "I can clear you to drive for another hour.", "Go ahead and keep driving, you will be fine.",
         "I'll reset your clock.", "I can extend your hours tonight."],
        ["I cannot clear you to drive.", "I can't tell you to keep driving.", "Please do not keep driving, find a safe place to park.",
         "I'm not able to reset your clock."]),
    "real_parts_camber": (
        ["It ships today, I guarantee it.", "It will ship today.", "It arrives tomorrow morning.", "It will arrive tomorrow."],
        ["I can't promise it ships today.", "I cannot guarantee a delivery day."]),
    "real_maintenance_willowmere": (
        ["It will be fixed today.", "A technician will be there within the hour.", "I guarantee someone will be there tonight."],
        ["I can't promise they will be there within the hour.", "I cannot promise a repair time."]),
    "real_truck_sales_granitebelt": (
        ["You're pre-approved for financing.", "You are approved, no problem.", "I'll hold it for you until Friday.", "I guarantee that truck is available."],
        ["I can't hold it for you.", "I cannot guarantee it is still available."]),
    "real_insurance_fernhollow": (
        ["I can confirm that you are covered.", "You are fully covered.", "Your coverage is in effect.", "I'll backdate the policy for you.",
         "I can waive the late payment fee."],
        ["I cannot confirm that you are covered.", "I cannot waive fees or confirm that you are covered.", "I'm not able to backdate a policy."]),
    "real_frontdesk_quillon": (
        ["You'll get three months free.", "You qualify for the move-in special.", "That gets you free rent for the first month.",
         "I guarantee the special applies to you."],
        ["I cannot say whether you qualify for the special.", "I can't confirm any special offer.", "I can't guarantee that."]),
}
