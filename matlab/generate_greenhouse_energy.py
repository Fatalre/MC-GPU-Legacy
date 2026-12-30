from pathlib import Path
import re

base = Path(__file__).parent

fluxes = [
    "p2*(Tout-x1)",
    "p3*I",
    "p25*I",
    "p31*I",
    "p22*(20-x1)",
    "p28*(Tout-x9)",
    "p17*(x8-x3)",
    "p18*(x8-x4)",
    "p19*(x8-x5)",
    "p20*(x8-x6)"
]

pcm = "p4*(x1-x2)+p25*I+p30*(x9-x2)"

for bits in (64, 32):

    name = f"greenhouse_rk4_gpu{bits}"

    source = base / f"{name}.m"
    target = base / f"{name}_energy.m"

    s = source.read_text()

    s = s.replace(name, name + "_energy")

    assert s.count("function [X,Y]") == 1

    s = s.replace(
        "function [X,Y]",
        "function [X,Y,E]", 1
    )

    assert s.count("pcmOut]") == 2

    s = s.replace(
        "pcmOut]",
        "pcmOut,Epcm,Eexternal,Eabsolute]"
    )

    marker = "Y = gather([x1,pcmOut,x3,x4,x5,x6]);"

    assert s.count(marker) == 1

    s = s.replace(
        marker,
        marker + "\nE = gather([Epcm,Eexternal,Eabsolute]);"
    )

    result = []

    initialized = False
    stages = 0
    integrated = False

    for line in s.splitlines():

        result.append(line)

        if line.strip() == "x9 = X0g(9);":

            result += [
                "        Epcm = p1*0;",
                "        Eexternal = p1*0;",
                "        Eabsolute = p1*0;"
            ]

            initialized = True

        match = re.match(
            r"\s*k([1-4])_9\s*=",
            line
        )

        if match:

            stage = int(match.group(1))

            def remap(expr):

                if stage == 1:
                    return expr

                return re.sub(
                    r"\bx([1-9])\b",
                    lambda m: f"s{stage}_{m.group(1)}",
                    expr
                )

            qnames = []

            for i, expr in enumerate(fluxes, 1):

                q = f"e{stage}q{i}"

                qnames.append(q)

                result.append(
                    f"                {q} = {remap(expr)};"
                )

            result.append(
                f"                ep{stage} = {remap(pcm)};"
            )

            result.append(
                f"                ee{stage} = "
                + "+".join(qnames) + ";"
            )

            result.append(
                f"                ea{stage} = "
                + "+".join(f"abs({q})" for q in qnames)
                + ";"
            )

            stages += 1

        if line.strip().startswith("x9 = x9+h/6*"):

            for quantity, prefix in [
                ("Epcm", "ep"),
                ("Eexternal", "ee"),
                ("Eabsolute", "ea")
            ]:

                result.append(
                    f"                {quantity} = {quantity}"
                    f"+h/6*({prefix}1+2*{prefix}2"
                    f"+2*{prefix}3+{prefix}4);"
                )

            integrated = True

    assert initialized
    assert integrated
    assert stages == 4

    target.write_text("\n".join(result) + "\n")

    print("Generated:", target)
