const form = document.getElementById("calc-form");
const field = id => document.getElementById(id);
const submitButton = form.querySelector('button[type="submit"]');
const cities = new Map();
const rubles = new Intl.NumberFormat("ru-RU", { style: "currency", currency: "RUB", maximumFractionDigits: 0 });

function showResult(message, isError = false) {
    const box = field("result-box");
    const output = field("price-display");
    box.style.opacity = "1";
    box.style.background = isError ? "rgba(231, 76, 60, 0.15)" : "rgba(163, 196, 243, 0.2)";
    output.style.color = isError ? "#a1271d" : "#2c3e50";
    output.style.fontSize = isError ? "18px" : "";
    output.textContent = message;
}

function updateFields() {
    const cityHasMetro = cities.get(field("city").value) === true;
    const needsDistance = cityHasMetro && field("has_metro").value === "1";
    const needsKitchen = field("rooms").value !== "0";
    for (const [group, input, visible] of [
        ["group_has_metro", "has_metro", cityHasMetro],
        ["group_metro_dist", "nearest_metro_distance_km", needsDistance],
        ["group_kitchen", "area_kitchen", needsKitchen],
    ]) {
        field(group).hidden = !visible;
        field(input).disabled = !visible;
        field(input).required = visible;
    }
}

async function loadCities() {
    try {
        const response = await fetch("/cities");
        if (!response.ok) throw new Error();
        const options = [];
        for (const { name, has_metro } of await response.json()) {
            cities.set(name, has_metro);
            options.push(new Option(name, name));
        }
        if (!options.length) throw new Error();
        field("city").replaceChildren(...options);
        if (cities.has("Москва")) field("city").value = "Москва";
        field("city").disabled = false;
        submitButton.disabled = false;
        updateFields();
    } catch {
        field("city").replaceChildren(new Option("Города недоступны", ""));
        showResult("Не удалось загрузить список городов. Обновите страницу.", true);
    }
}

function validationMessage(detail) {
    const error = detail?.[0];
    if (!error) return "Проверьте параметры квартиры";
    const id = error.loc.at(-1);
    const label = id && form.querySelector(`label[for="${CSS.escape(String(id))}"]`);
    return label ? `Проверьте поле «${label.textContent}»` : error.msg.replace(/^Value error, /, "");
}

form.addEventListener("submit", async event => {
    event.preventDefault();
    if (submitButton.disabled) return;
    submitButton.disabled = true;
    showResult("Рассчитываем цену…");
    const request = Object.fromEntries([...form.querySelectorAll("input, select")].map(input => [
        input.id,
        ["city", "house_type"].includes(input.id) ? input.value : input.disabled ? 0 : Number(input.value),
    ]));
    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(request),
        });
        if (response.status === 422) {
            showResult(validationMessage((await response.json()).detail), true);
        } else if (response.ok) {
            const { predicted_price_rubles } = await response.json();
            showResult(rubles.format(Math.round(predicted_price_rubles / 1000) * 1000));
        } else {
            showResult("Сервис временно недоступен. Попробуйте ещё раз.", true);
        }
    } catch {
        showResult("Не удалось получить прогноз. Проверьте соединение и попробуйте ещё раз.", true);
    } finally {
        submitButton.disabled = false;
    }
});

for (const id of ["city", "has_metro", "rooms"]) {
    field(id).addEventListener("change", updateFields);
}
loadCities();
