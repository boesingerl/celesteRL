-- Decode the geometry needed by the flood-fill inspection tool.
-- Usage: luajit extract_celeste_map.lua /path/to/Loenn map.bin [room ...]

local loenn = assert(arg[1], "first argument must be the Lonn checkout")
local mapPath = assert(arg[2], "second argument must be a Celeste map")
package.path = loenn .. "/src/?.lua;" .. loenn .. "/src/?/init.lua;" .. package.path

package.preload.utf8 = package.preload.utf8 or function()
    return { len = function(value) return #value end }
end

local wanted = {}
for index = 3, #arg do wanted[arg[index]] = true end
local filterRooms = next(wanted) ~= nil

local decoder = coroutine.create(function()
    return require("mapcoder").decodeFile(mapPath)
end)
local decoded
while coroutine.status(decoder) ~= "dead" do
    local ok, value = coroutine.resume(decoder)
    assert(ok, value)
    if coroutine.status(decoder) == "dead" then decoded = value end
end
assert(decoded, "map did not decode")

local result = { package = decoded._package, rooms = {} }
for _, section in ipairs(decoded.__children or {}) do
    if section.__name == "levels" then
        for _, room in ipairs(section.__children or {}) do
            if not filterRooms or wanted[room.name] then
                local output = {
                    name = room.name,
                    x = room.x,
                    y = room.y,
                    width = room.width,
                    height = room.height,
                    solids = "",
                    spawns = {}
                }
                for _, child in ipairs(room.__children or {}) do
                    if child.__name == "solids" then
                        output.solids = child.innerText or ""
                    elseif child.__name == "entities" then
                        for _, entity in ipairs(child.__children or {}) do
                            if entity.__name == "player" then
                                table.insert(output.spawns, { x = entity.x, y = entity.y })
                            end
                        end
                    end
                end
                table.insert(result.rooms, output)
            end
        end
    end
end

local json = require("lib.dkjson")
io.write(json.encode(result))
