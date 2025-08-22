const fs = require('fs');

const filePath = './aeropuerto_STG_6_fix.json';
const json = JSON.parse(fs.readFileSync(filePath, 'utf8'));
const segments = json.content;

// Assign sequential IDs as strings, starting from "1"
let nextId = 1;
let prevEnd = null;

for (let i = 0; i < segments.length; i++) {
    // Assign ID if missing or not a string/number
    segments[i].id = String(nextId++);
    // Optionally, fix times to be continuous (uncomment if needed)
    // if (prevEnd !== null) {
    //     const duration = segments[i].end - segments[i].start;
    //     segments[i].start = prevEnd;
    //     segments[i].end = prevEnd + duration;
    // }
    prevEnd = segments[i].end;
}

// Save the fixed JSON back to file
fs.writeFileSync('./test_fixed_ids.json', JSON.stringify(json, null, 2));
console.log('IDs fixed and written to test_fixed_ids.json');