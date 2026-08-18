-- Generate the deterministic benchmark map using Lönn's canonical mapcoder.
-- Usage: luajit tools/build_benchmark_map.lua /path/to/Loenn [output.bin]

local loenn = assert(arg[1], "first argument must be the Lönn checkout")
local output = arg[2] or "Maps/boesingerl/celesteRL/Benchmark.bin"
package.path = loenn .. "/src/?.lua;" .. loenn .. "/src/?/init.lua;" .. package.path

-- The standalone LuaJIT package does not expose Lua 5.3's utf8 module. The
-- benchmark data is ASCII-only, so byte length and codepoint length coincide.
package.preload.utf8 = package.preload.utf8 or function()
    return { len = function(value) return #value end }
end

local mapcoder = require("mapcoder")

local function tileRow(row, kind)
    local tiles = {}
    for column = 0, 39 do
        local solid = row >= 21
        if kind == "jump" then
            local first = row >= 19 and row <= 20 and column >= 14 and column <= 15
            local second = row >= 18 and row <= 20 and column >= 27 and column <= 28
            solid = solid or first or second
        elseif kind == "dash" then
            solid = row >= 21 and not (column >= 15 and column <= 25)
        elseif kind == "grab" then
            local wall = row >= 8 and row <= 20 and column >= 20 and column <= 21
            solid = solid or wall
        end
        tiles[column + 1] = solid and "1" or "0"
    end
    return table.concat(tiles)
end

local function room(name, x, y, playerX, kind)
    local rows = {}
    for row = 0, 22 do table.insert(rows, tileRow(row, kind)) end
    return {
        __name = "level", name = name, x = x, y = y, width = 320, height = 180,
        dark = false, space = false, underwater = false, whisper = false,
        musicLayer1 = true, musicLayer2 = true, musicLayer3 = true, musicLayer4 = true,
        windPattern = "None", music = "", alt_music = "", ambience = "",
        musicProgress = "", ambienceProgress = "", c = 0,
        __children = {
            { __name = "solids", innerText = table.concat(rows, "\n") },
            { __name = "bg", innerText = "" },
            { __name = "entities", __children = {
                { __name = "player", id = 1, x = playerX, y = 168 }
            }}
        }
    }
end

local data = {
    __name = "Map",
    _package = "celesteRL",
    __children = {
        { __name = "levels", __children = {
            room("jump_start", 0, 0, 32, "jump"),
            room("jump_goal", 320, 0, 16, "flat"),
            room("dash_start", 0, 360, 32, "dash"),
            room("dash_goal", 320, 360, 16, "flat"),
            room("grab_start", 0, 720, 32, "grab"),
            room("grab_goal", 320, 720, 16, "flat")
        }},
        { __name = "Style", __children = {
            { __name = "Foregrounds", __children = {} },
            { __name = "Backgrounds", __children = {} }
        }}
    }
}

local encoder = coroutine.create(function() mapcoder.encodeFile(output, data) end)
while coroutine.status(encoder) ~= "dead" do
    local ok, err = coroutine.resume(encoder)
    assert(ok, err)
end
print("wrote " .. output)
